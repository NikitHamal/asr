import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import zlib from "node:zlib";

const D_MODEL = 4;
const VOCAB_SIZE = 4; // 0=<blk>, 1=▁नेपाल, 2=▁नेपाली, 3=▁छ

// Deterministic logits that produce >=2 beam hypotheses so rescoreWithAed() actually invokes AED.
function makeAmbiguousLogp(T) {
  const lp = new Float32Array(T * VOCAB_SIZE);
  for (let t = 0; t < T; t++) {
    const o = t * VOCAB_SIZE;
    if (t === 0) {
      lp[o + 0] = -3.0;
      lp[o + 1] = -0.7; // ▁नेपाल
      lp[o + 2] = -0.8; // ▁नेपाली
      lp[o + 3] = -4.0;
    } else if (t === 1) {
      lp[o + 0] = -0.2;
      lp[o + 1] = -3.0;
      lp[o + 2] = -3.0;
      lp[o + 3] = -3.0;
    } else if (t === 2) {
      lp[o + 0] = -3.0;
      lp[o + 1] = -4.0;
      lp[o + 2] = -4.0;
      lp[o + 3] = -0.2; // ▁छ
    } else {
      lp[o + 0] = -0.1;
      lp[o + 1] = -4.0;
      lp[o + 2] = -4.0;
      lp[o + 3] = -4.0;
    }
  }
  return lp;
}

const MOCK_ORT_SOURCE = `
export const env = { wasm: { wasmPaths: "", numThreads: 1, proxy: false, wasmBinary: undefined } };
export class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
    this.location = "cpu";
  }
}
export const InferenceSession = {
  async create(bytes) {
    const tag = new TextDecoder().decode(bytes.subarray(0, 16));
    if (tag.startsWith("ONNX_AED")) {
      return {
        inputMetadata: [],
        async run(feeds) {
          if (!(feeds.enc_hidden instanceof Tensor)) {
            throw new Error('invalid data location: undefined for input "enc_hidden"');
          }
          globalThis.__onnxAedCalls.push({
            encHidden: feeds.enc_hidden,
            ysIn: feeds.ys_in,
            ysMask: feeds.ys_mask,
          });
          const N = feeds.ys_in.dims[0];
          const scores = new Float32Array(N);
          // Favor hypothesis index 1 (▁नेपाली ▁छ) over index 0 (▁नेपाल ▁छ) so AED rescoring visibly affects selection.
          for (let i = 0; i < N; i++) {
            scores[i] = i === 1 ? -1.0 : -20.0;
          }
          return { scores: new Tensor("float32", scores, [N]) };
        },
        async release() {},
      };
    }
    if (tag.startsWith("ONNX_STREAM")) {
      return {
        inputMetadata: [],
        async run(feeds) {
          const frames = feeds.feats.dims[1];
          const T = Math.max(1, Math.floor(frames / 4));
          const lp = globalThis.__makeAmbiguousLogp(T);
          const enc = new Float32Array(T * ${D_MODEL});
          for (let i = 0; i < enc.length; i++) enc[i] = 0.25 + (i % 7) * 0.1;
          return {
            logp: new Tensor("float32", lp, [1, T, ${VOCAB_SIZE}]),
            enc_hidden: new Tensor("float32", enc, [1, T, ${D_MODEL}]),
            new_offset: feeds.offset,
            new_cache_k: feeds.cache_k,
            new_cache_v: feeds.cache_v,
            new_cache_conv: feeds.cache_conv,
            new_cache_sub1: feeds.cache_sub1,
            new_cache_sub2: feeds.cache_sub2,
          };
        },
        async release() {},
      };
    }
    return {
      inputMetadata: [],
      async run(feeds) {
        const frames = feeds.feats.dims[1];
        const T = Math.max(4, Math.floor(frames / 4));
        const lp = globalThis.__makeAmbiguousLogp(T);
        const enc = new Float32Array(T * ${D_MODEL});
        return {
          logp: new Tensor("float32", lp, [1, T, ${VOCAB_SIZE}]),
          enc_hidden: new Tensor("float32", enc, [1, T, ${D_MODEL}]),
        };
      },
      async release() {},
    };
  },
};
`;

const MOCK_GGUF_SESSION_SOURCE = `
export async function preloadShrotaWasm() { return { ready: true }; }
export async function createShrotaConformerSession(bytes) {
  if (!bytes || bytes.byteLength < 24) throw new Error("Invalid GGUF");
  return {
    backend: "gguf-wasm",
    dModel: ${D_MODEL},
    runOffline(_mel, frames) {
      const T = Math.max(4, Math.floor(frames / 4));
      const lp = globalThis.__makeAmbiguousLogp(T);
      if (globalThis.__customOfflineEncHidden !== undefined) {
        return { lp, T, encHidden: globalThis.__customOfflineEncHidden };
      }
      const encData = new Float32Array(T * ${D_MODEL});
      for (let i = 0; i < encData.length; i++) encData[i] = 0.5 + (i % 5) * 0.1;
      globalThis.__lastOfflineEncData = encData;
      return { lp, T, encHidden: { data: encData, dims: [1, T, ${D_MODEL}] } };
    },
    streamReset() {},
    streamStep(_mel, frames) {
      const T = Math.max(1, Math.floor(frames / 4));
      const lp = globalThis.__makeAmbiguousLogp(T);
      const encData = new Float32Array(T * ${D_MODEL});
      for (let i = 0; i < encData.length; i++) encData[i] = 0.75 + (i % 3) * 0.1;
      return { lp, T, encHidden: { data: encData, dims: [1, T, ${D_MODEL}] } };
    },
    release() {},
    dispose() {},
  };
}
export async function createShrotaAedSession() {
  throw new Error("Unexpected GGUF AED session creation in ONNX AED test");
}
`;

const HOOK_SOURCE = `
export async function resolve(specifier, context, nextResolve) {
  if (specifier.endsWith("/vendor/ort.wasm.min.mjs") || specifier === "../vendor/ort.wasm.min.mjs") {
    return { url: "mock:ort-aed-tensor", shortCircuit: true };
  }
  if (specifier === "./gguf_session.js" || specifier.endsWith("/js/gguf_session.js")) {
    return { url: "mock:gguf-aed-tensor", shortCircuit: true };
  }
  return nextResolve(specifier, context);
}
export async function load(url, context, nextLoad) {
  if (url === "mock:ort-aed-tensor") {
    return { format: "module", source: ${JSON.stringify(MOCK_ORT_SOURCE)}, shortCircuit: true };
  }
  if (url === "mock:gguf-aed-tensor") {
    return { format: "module", source: ${JSON.stringify(MOCK_GGUF_SESSION_SOURCE)}, shortCircuit: true };
  }
  return nextLoad(url, context);
}
`;

register(`data:text/javascript,${encodeURIComponent(HOOK_SOURCE)}`);

globalThis.__makeAmbiguousLogp = makeAmbiguousLogp;
globalThis.__onnxAedCalls = [];
globalThis.__customOfflineEncHidden = undefined;
globalThis.__lastOfflineEncData = null;

const posted = [];
globalThis.self = {
  postMessage(msg) {
    posted.push(msg);
  },
  onmessage: null,
};

const ort = await import("../vendor/ort.wasm.min.mjs");
const { clearLMCache } = await import("../js/lm.js");
const { handleWorkerMessage, clearTiers, resetWasmPrefetch } = await import(
  "../js/asr-worker.js"
);

const VALID_LM_GZ = zlib.gzipSync(
  Buffer.from(
    JSON.stringify({
      order: 3,
      D: 0.5,
      V: 3,
      N: 10,
      words: ["नेपाल", "नेपाली", "छ"],
      uni: [4, 4, 2],
      bc: [],
      bt: [],
      bn: [],
      bo: [0],
      bw: [],
      bk: [],
      tc: [],
      tt: [],
      tn: [],
      to: [0],
      tw: [],
      tk: [],
    }),
    "utf8"
  )
);

function makeBytes(prefix, size = 64) {
  const buf = new Uint8Array(size);
  const enc = new TextEncoder().encode(prefix);
  buf.set(enc.subarray(0, Math.min(enc.length, size)), 0);
  return buf;
}

function makeMockGguf(size = 64) {
  const buf = new Uint8Array(size);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, 0x46554747, true); // "GGUF"
  dv.setUint32(4, 3, true);
  return buf;
}

function jsonResp(obj) {
  return {
    ok: true,
    status: 200,
    headers: new Headers({ "content-type": "application/json" }),
    async json() {
      return obj;
    },
  };
}

function bytesResp(u8) {
  return {
    ok: true,
    status: 200,
    headers: new Headers({ "content-length": String(u8.byteLength) }),
    body: null,
    async arrayBuffer() {
      return u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
    },
  };
}

function createFixtureFetch({ failAedGguf = true, includeGguf = true } = {}) {
  const fetched = [];
  const meta = {
    label: "Test Swara",
    onnx: ["model.int8.onnx"],
    stream_onnx: ["model.stream.int8.onnx"],
    aed_onnx: ["aed_rescorer.int8.onnx"],
    ...(includeGguf ? { gguf_file: "model.q8_0.gguf", aed_gguf: "aed.q8_0.gguf" } : {}),
    lm_file: "lm.json.gz",
    alpha: 0.25,
    beta: 2.0,
    aed_lambda: 0.35,
    aed_nbest: 4,
    stream_cfg: {
      chunk_frames: 8,
      d_model: D_MODEL,
      n_layers: 1,
      n_heads: 1,
      d_head: D_MODEL,
      left_ctx: 4,
      conv_kernel: 3,
      sub_ctx: 2,
    },
  };
  const cmvn = {
    mean: new Array(80).fill(0),
    std: new Array(80).fill(1),
  };
  const tokenizer = {
    pieces: ["<blk>", "▁नेपाल", "▁नेपाली", "▁छ"],
  };

  const fetchImpl = async (url) => {
    const s = String(url);
    fetched.push(s);
    if (s.endsWith("meta.json")) return jsonResp(meta);
    if (s.endsWith("cmvn.json")) return jsonResp(cmvn);
    if (s.endsWith("tokenizer.json")) return jsonResp(tokenizer);
    if (s.endsWith("lm.json.gz")) return bytesResp(new Uint8Array(VALID_LM_GZ));
    if (s.endsWith("lm.bin.gz")) return { ok: false, status: 404, headers: new Headers() };
    if (s.endsWith("model.q8_0.gguf")) {
      return includeGguf ? bytesResp(makeMockGguf()) : { ok: false, status: 404, headers: new Headers() };
    }
    if (s.endsWith("aed.q8_0.gguf")) {
      return failAedGguf ? { ok: false, status: 404, headers: new Headers() } : bytesResp(makeMockGguf());
    }
    if (s.endsWith("aed_rescorer.int8.onnx")) return bytesResp(makeBytes("ONNX_AED"));
    if (s.endsWith("model.stream.int8.onnx")) return bytesResp(makeBytes("ONNX_STREAM"));
    if (s.endsWith("model.int8.onnx")) return bytesResp(makeBytes("ONNX_OFFLINE"));
    return { ok: false, status: 404, headers: new Headers() };
  };

  return { fetch: fetchImpl, fetched };
}

let rpcSeq = 1;
async function rpc(payload) {
  const id = rpcSeq++;
  await handleWorkerMessage({ data: { ...payload, id }, ports: [] });
  const resp = posted.find((m) => m.type === "response" && m.id === id);
  assert.ok(resp, `Missing response for id=${id}`);
  return resp;
}

function makeSineWave(samples = 16000) {
  const w = new Float32Array(samples);
  for (let i = 0; i < samples; i++) w[i] = 0.2 * Math.sin((2 * Math.PI * 220 * i) / 16000);
  return w;
}

test("Shrota stopStream (mode: beam, finalize: false) normalizes concatenated encHidden for GGUF streaming encoder + ONNX AED", async () => {
  clearTiers();
  clearLMCache();
  resetWasmPrefetch();
  globalThis.__onnxAedCalls = [];
  globalThis.__customOfflineEncHidden = undefined;

  const origFetch = globalThis.fetch;
  const origWarn = console.warn;
  console.warn = () => {};
  const { fetch, fetched } = createFixtureFetch({ failAedGguf: true, includeGguf: true });
  globalThis.fetch = fetch;

  try {
    const tierKey = "http://localhost/swara_gguf_stream/";
    const loadRes = await rpc({
      type: "load",
      tierKey,
      baseUrl: tierKey,
      pageBase: "http://localhost/",
      loadLm: true,
      preferGguf: true,
    });
    assert.equal(loadRes.ok, true, `load failed: ${loadRes.error}`);
    assert.equal(loadRes.data.backend, "gguf-wasm");

    const startRes = await rpc({
      type: "start-stream",
      tierKey,
      useStreaming: true,
      livePreview: true,
    });
    assert.equal(startRes.ok, true);
    assert.equal(startRes.data.streamingMode, "stateful");

    const wave = makeSineWave(16000);
    const step = 5120;
    for (let p = 0; p < wave.length; p += step) {
      const chunk = wave.subarray(p, Math.min(p + step, wave.length));
      await handleWorkerMessage({
        data: { type: "audio-chunk", pcm: chunk, finalChunk: p + step >= wave.length },
      });
    }

    const stopRes = await rpc({
      type: "stop-stream",
      mode: "beam",
      finalize: false,
    });
    assert.equal(stopRes.ok, true, `stop-stream failed: ${stopRes.error}`);
    assert.equal(stopRes.data.result.mode, "beam+LM+rescorer");
    assert.equal(globalThis.__onnxAedCalls.length, 1);
    const call = globalThis.__onnxAedCalls[0];
    assert.ok(call.encHidden instanceof ort.Tensor);
    assert.equal(call.encHidden.type, "float32");
    assert.equal(call.encHidden.dims[0], 1);
    assert.ok(call.encHidden.dims[1] > 0);
    assert.equal(call.encHidden.dims[2], D_MODEL);
    assert.ok(fetched.some((u) => u.endsWith("aed_rescorer.int8.onnx")));

    await rpc({ type: "dispose", tierKey });
  } finally {
    globalThis.fetch = origFetch;
    console.warn = origWarn;
  }
});

test("Shrota stopStream (mode: beam, finalize: false) normalizes concatenated encHidden for ONNX streaming encoder + ONNX AED", async () => {
  clearTiers();
  clearLMCache();
  resetWasmPrefetch();
  globalThis.__onnxAedCalls = [];
  globalThis.__customOfflineEncHidden = undefined;

  const origFetch = globalThis.fetch;
  const origWarn = console.warn;
  console.warn = () => {};
  const { fetch } = createFixtureFetch({ failAedGguf: true, includeGguf: false });
  globalThis.fetch = fetch;

  try {
    const tierKey = "http://localhost/swara_onnx_stream/";
    const loadRes = await rpc({
      type: "load",
      tierKey,
      baseUrl: tierKey,
      pageBase: "http://localhost/",
      loadLm: true,
      preferGguf: false,
    });
    assert.equal(loadRes.ok, true, `load failed: ${loadRes.error}`);
    assert.equal(loadRes.data.backend, "onnx-wasm");

    const startRes = await rpc({
      type: "start-stream",
      tierKey,
      useStreaming: true,
      livePreview: true,
    });
    assert.equal(startRes.ok, true);
    assert.equal(startRes.data.streamingMode, "stateful");

    const wave = makeSineWave(16000);
    const step = 5120;
    for (let p = 0; p < wave.length; p += step) {
      const chunk = wave.subarray(p, Math.min(p + step, wave.length));
      await handleWorkerMessage({
        data: { type: "audio-chunk", pcm: chunk, finalChunk: p + step >= wave.length },
      });
    }

    const stopRes = await rpc({
      type: "stop-stream",
      mode: "beam",
      finalize: false,
    });
    assert.equal(stopRes.ok, true, `stop-stream failed: ${stopRes.error}`);
    assert.equal(stopRes.data.result.mode, "beam+LM+rescorer");
    assert.equal(globalThis.__onnxAedCalls.length, 1);
    const call = globalThis.__onnxAedCalls[0];
    assert.ok(call.encHidden instanceof ort.Tensor);
    assert.equal(call.encHidden.type, "float32");
    assert.equal(call.encHidden.dims[2], D_MODEL);

    await rpc({ type: "dispose", tierKey });
  } finally {
    globalThis.fetch = origFetch;
    console.warn = origWarn;
  }
});

test("Shrota offline transcribe with GGUF acoustic + ONNX AED fallback wraps Float32Array without copying and validates malformed encHidden", async () => {
  clearTiers();
  clearLMCache();
  resetWasmPrefetch();
  globalThis.__onnxAedCalls = [];
  globalThis.__customOfflineEncHidden = undefined;
  globalThis.__lastOfflineEncData = null;

  const origFetch = globalThis.fetch;
  const origWarn = console.warn;
  console.warn = () => {};
  const { fetch } = createFixtureFetch({ failAedGguf: true, includeGguf: true });
  globalThis.fetch = fetch;

  try {
    const tierKey = "http://localhost/swara_gguf_offline/";
    const loadRes = await rpc({
      type: "load",
      tierKey,
      baseUrl: tierKey,
      pageBase: "http://localhost/",
      loadLm: true,
      preferGguf: true,
    });
    assert.equal(loadRes.ok, true);
    assert.equal(loadRes.data.backend, "gguf-wasm");

    const wave = makeSineWave(16000);
    const txRes = await rpc({
      type: "transcribe",
      tierKey,
      wave,
      opts: { mode: "beam" },
    });
    assert.equal(txRes.ok, true, `transcribe failed: ${txRes.error}`);
    assert.equal(txRes.data.mode, "beam+LM+rescorer");
    assert.equal(globalThis.__onnxAedCalls.length, 1);
    const wrapped = globalThis.__onnxAedCalls[0].encHidden;
    assert.ok(wrapped instanceof ort.Tensor);
    assert.strictEqual(
      wrapped.data,
      globalThis.__lastOfflineEncData,
      "Expected zero-copy reuse of Float32Array buffer"
    );

    // Malformed encHidden (missing dims) must fail clearly before calling aedSession.run().
    globalThis.__onnxAedCalls = [];
    globalThis.__customOfflineEncHidden = { data: new Float32Array(16) };
    const badRes = await rpc({
      type: "transcribe",
      tierKey,
      wave,
      opts: { mode: "beam" },
    });
    assert.equal(badRes.ok, false);
    assert.match(badRes.error, /Invalid enc_hidden tensor/i);
    assert.equal(globalThis.__onnxAedCalls.length, 0);

    await rpc({ type: "dispose", tierKey });
  } finally {
    globalThis.__customOfflineEncHidden = undefined;
    globalThis.fetch = origFetch;
    console.warn = origWarn;
  }
});
