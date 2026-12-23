// Zero-dependency WASM SIMD128 session wrapper for Shrota ASR GGUF v3 models:
//   - Conformer-CTC ("shrota-conformer"): unified offline + stateful streaming
//   - AuxAED Rescorer ("shrota-aed"): teacher-forced N-best hypothesis scoring
import createShrotaWasm from "../wasm/shrota_wasm.js";

const GGUF_MAGIC = 0x46554747; // "GGUF" LE
const ARCH_CONFORMER = 1;
const ARCH_AED = 2;

let _wasmPromise = null;

function isValidGguf(bytes) {
  if (!bytes || bytes.byteLength < 24) return false;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return dv.getUint32(0, true) === GGUF_MAGIC && dv.getUint32(4, true) === 3;
}

export function getShrotaWasm(opts = {}) {
  if (opts && opts.wasmBinary) {
    return createShrotaWasm({ wasmBinary: opts.wasmBinary });
  }
  if (!_wasmPromise) {
    _wasmPromise = (async () => {
      const wasmUrl = new URL("../wasm/shrota_wasm.wasm", import.meta.url);
      if (wasmUrl.protocol === "file:") {
        // Node.js test harness fallback without touching browser bundles
        const fs = await import("node:fs");
        const buf = fs.readFileSync(wasmUrl);
        return createShrotaWasm({ wasmBinary: buf });
      }
      return createShrotaWasm({
        locateFile: (p) => (p.endsWith(".wasm") ? wasmUrl.href : p),
      });
    })().catch((err) => {
      _wasmPromise = null;
      throw err;
    });
  }
  return _wasmPromise;
}

export function preloadShrotaWasm(opts = {}) {
  return getShrotaWasm(opts);
}

export function resetShrotaWasm() {
  _wasmPromise = null;
}

function allocCopyU8(mod, bytes) {
  const ptr = mod._malloc(bytes.byteLength);
  if (!ptr) throw new Error("WASM OOM allocating model buffer");
  new Uint8Array(mod.HEAPU8.buffer, ptr, bytes.byteLength).set(bytes);
  return ptr;
}

function allocCopyF32(mod, arr) {
  const nbytes = arr.byteLength;
  const ptr = mod._malloc(Math.max(4, nbytes));
  if (!ptr) throw new Error("WASM OOM allocating float32 input");
  if (nbytes > 0) {
    new Float32Array(mod.HEAPU8.buffer, ptr, arr.length).set(arr);
  }
  return ptr;
}

function allocCopyI32(mod, arr) {
  const nbytes = arr.byteLength;
  const ptr = mod._malloc(Math.max(4, nbytes));
  if (!ptr) throw new Error("WASM OOM allocating int32 input");
  if (nbytes > 0) {
    new Int32Array(mod.HEAPU8.buffer, ptr, arr.length).set(arr);
  }
  return ptr;
}

function createHandleFromBytes(mod, rawBytes, expectedArch) {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  if (!isValidGguf(bytes)) {
    throw new Error("Invalid GGUF v3 magic or truncated buffer");
  }
  const ptr = allocCopyU8(mod, bytes);
  let handle = 0;
  try {
    handle = mod._shrota_create_from_buffer(ptr, bytes.byteLength);
  } finally {
    mod._free(ptr);
  }
  if (handle <= 0) {
    throw new Error(`Shrota GGUF init failed (code=${handle})`);
  }
  const arch = mod._shrota_get_arch(handle);
  if (arch !== expectedArch) {
    mod._shrota_destroy(handle);
    throw new Error(`Unexpected GGUF arch=${arch} (expected ${expectedArch})`);
  }
  return handle;
}

export async function createShrotaConformerSession(rawBytes, opts = {}) {
  const mod = await getShrotaWasm(opts);
  const handle = createHandleFromBytes(mod, rawBytes, ARCH_CONFORMER);
  const vocabSize = mod._shrota_get_vocab(handle);
  const dModel = mod._shrota_get_d_model(handle);
  const nMels = mod._shrota_get_n_mels(handle);
  const maxCacheLen = mod._shrota_get_max_cache_len(handle);
  const chunkFrames = mod._shrota_get_chunk_frames(handle);
  const hasEncHidden = mod._shrota_get_has_enc_hidden(handle) !== 0;

  let disposed = false;
  const ensureAlive = () => {
    if (disposed) throw new Error("Shrota Conformer GGUF session already disposed");
  };

  return {
    backend: "gguf-wasm",
    vocabSize,
    dModel,
    nMels,
    maxCacheLen,
    chunkFrames,
    hasEncHidden,

    runOffline(melData, frames) {
      ensureAlive();
      if (!melData || frames < 4) {
        return { lp: new Float32Array(0), T: 0, encHidden: null };
      }
      if (melData.length !== frames * nMels) {
        throw new Error(`Expected ${frames * nMels} mel floats, got ${melData.length}`);
      }
      const tOut = mod._shrota_offline_out_len(handle, frames);
      const fPtr = allocCopyF32(mod, melData);
      const lpBytes = tOut * vocabSize * 4;
      const hdBytes = hasEncHidden ? tOut * dModel * 4 : 0;
      const lpPtr = mod._malloc(Math.max(4, lpBytes));
      const hdPtr = hasEncHidden ? mod._malloc(Math.max(4, hdBytes)) : 0;
      if (!lpPtr || (hasEncHidden && !hdPtr)) {
        mod._free(fPtr);
        if (lpPtr) mod._free(lpPtr);
        if (hdPtr) mod._free(hdPtr);
        throw new Error("WASM OOM allocating offline output buffers");
      }
      try {
        const got = mod._shrota_run_offline(handle, fPtr, frames, lpPtr, hdPtr);
        if (got < 0) throw new Error(`shrota_run_offline failed (code=${got})`);
        const lp = new Float32Array(mod.HEAPU8.buffer, lpPtr, got * vocabSize).slice();
        const encHidden = hasEncHidden
          ? {
              data: new Float32Array(mod.HEAPU8.buffer, hdPtr, got * dModel).slice(),
              dims: [1, got, dModel],
            }
          : null;
        return { lp, T: got, encHidden };
      } finally {
        mod._free(fPtr);
        mod._free(lpPtr);
        if (hdPtr) mod._free(hdPtr);
      }
    },

    streamReset() {
      ensureAlive();
      const rc = mod._shrota_stream_reset(handle);
      if (rc !== 0) throw new Error(`shrota_stream_reset failed (code=${rc})`);
    },

    streamStep(melData, frames) {
      ensureAlive();
      if (!melData || frames <= 0 || frames % 4 !== 0) {
        throw new Error(`streamStep requires frames > 0 and multiple of 4, got ${frames}`);
      }
      if (melData.length !== frames * nMels) {
        throw new Error(`Expected ${frames * nMels} mel floats, got ${melData.length}`);
      }
      const tOut = frames / 4;
      const fPtr = allocCopyF32(mod, melData);
      const lpPtr = mod._malloc(Math.max(4, tOut * vocabSize * 4));
      if (!lpPtr) {
        mod._free(fPtr);
        throw new Error("WASM OOM allocating stream output buffer");
      }
      try {
        const got = mod._shrota_stream_step(handle, fPtr, frames, lpPtr);
        if (got < 0) throw new Error(`shrota_stream_step failed (code=${got})`);
        const lp = new Float32Array(mod.HEAPU8.buffer, lpPtr, got * vocabSize).slice();
        return { lp, T: got };
      } finally {
        mod._free(fPtr);
        mod._free(lpPtr);
      }
    },

    release() {
      if (!disposed) {
        disposed = true;
        mod._shrota_destroy(handle);
      }
    },
    dispose() {
      this.release();
    },
  };
}

export async function createShrotaAedSession(rawBytes, opts = {}) {
  const mod = await getShrotaWasm(opts);
  const handle = createHandleFromBytes(mod, rawBytes, ARCH_AED);
  const vocabSize = mod._shrota_get_vocab(handle);
  const dModel = mod._shrota_get_d_model(handle);

  let disposed = false;
  const ensureAlive = () => {
    if (disposed) throw new Error("Shrota AED GGUF session already disposed");
  };

  return {
    backend: "gguf-wasm",
    vocabSize,
    dModel,

    scoreAed(encHiddenData, tEnc, ysInInt32, ysMaskFloat32, N, S) {
      ensureAlive();
      if (!encHiddenData || tEnc <= 0 || N <= 0 || S <= 0) {
        return new Float32Array(0);
      }
      if (encHiddenData.length !== tEnc * dModel) {
        throw new Error(`Expected ${tEnc * dModel} enc_hidden floats, got ${encHiddenData.length}`);
      }
      const encPtr = allocCopyF32(mod, encHiddenData);
      const ysPtr = allocCopyI32(mod, ysInInt32);
      const maskPtr = allocCopyF32(mod, ysMaskFloat32);
      const outPtr = mod._malloc(Math.max(4, N * 4));
      if (!outPtr) {
        mod._free(encPtr);
        mod._free(ysPtr);
        mod._free(maskPtr);
        throw new Error("WASM OOM allocating AED scores buffer");
      }
      try {
        const rc = mod._shrota_aed_score(handle, encPtr, tEnc, ysPtr, maskPtr, N, S, outPtr);
        if (rc !== 0) throw new Error(`shrota_aed_score failed (code=${rc})`);
        return new Float32Array(mod.HEAPU8.buffer, outPtr, N).slice();
      } finally {
        mod._free(encPtr);
        mod._free(ysPtr);
        mod._free(maskPtr);
        mod._free(outPtr);
      }
    },

    release() {
      if (!disposed) {
        disposed = true;
        mod._shrota_destroy(handle);
      }
    },
    dispose() {
      this.release();
    },
  };
}
