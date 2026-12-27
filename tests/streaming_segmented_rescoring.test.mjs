import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import zlib from "node:zlib";

const D_MODEL = 16;
const VOCAB_SIZE = 5; // 0=<blk>, 1=▁नेपाल, 2=▁नेपाली, 3=▁छ, 4=▁राम्रो
const MAX_STREAM_SEG_FRAMES = 550; // 22.0 s * 25 Hz
const AED_MAX_LEN = 512;

// Generates per-frame log-probs with configurable speech/silence schedule.
// On speech frames, emits alternating ambiguous tokens (▁नेपाल / ▁नेपाली) and ▁छ so beamSearchNBest
// produces >=2 hypotheses and rescoreWithAed runs on every segment.
function makeChunkLogp(T, startFrame, { pauseEveryFrames = 0, pauseLenFrames = 20 } = {}) {
  const lp = new Float32Array(T * VOCAB_SIZE);
  for (let t = 0; t < T; t++) {
    const gf = startFrame + t;
    const o = t * VOCAB_SIZE;
    const inPause =
      pauseEveryFrames > 0 &&
      gf % (pauseEveryFrames + pauseLenFrames) >= pauseEveryFrames;
    if (inPause) {
      lp[o + 0] = -0.05;
      lp[o + 1] = -6.0;
      lp[o + 2] = -6.0;
      lp[o + 3] = -6.0;
      lp[o + 4] = -6.0;
      continue;
    }
    const phase = gf % 4;
    if (phase === 0) {
      lp[o + 0] = -3.0;
      lp[o + 1] = -0.68; // ▁नेपाल
      lp[o + 2] = -0.74; // ▁नेपाली
      lp[o + 3] = -5.0;
      lp[o + 4] = -5.0;
    } else if (phase === 1) {
      lp[o + 0] = -0.05;
      lp[o + 1] = -5.0;
      lp[o + 2] = -5.0;
      lp[o + 3] = -5.0;
      lp[o + 4] = -5.0;
    } else if (phase === 2) {
      lp[o + 0] = -3.0;
      lp[o + 1] = -5.0;
      lp[o + 2] = -5.0;
      lp[o + 3] = -0.15; // ▁छ
      lp[o + 4] = -5.0;
    } else {
      lp[o + 0] = -0.05;
      lp[o + 1] = -5.0;
      lp[o + 2] = -5.0;
      lp[o + 3] = -5.0;
      lp[o + 4] = -5.0;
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
            throw new Error("enc_hidden must be an ort.Tensor");
          }
          const N = feeds.ys_in.dims[0];
          const S = feeds.ys_in.dims[1];
          const T = feeds.enc_hidden.dims[1];
          globalThis.__aedCalls.push({ backend: "onnx", T, N, S });
          const scores = new Float32Array(N);
          for (let i = 0; i < N; i++) scores[i] = i === 1 ? -0.5 : -10.0;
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
          const startFrame = globalThis.__streamFrameCursor;
          globalThis.__streamFrameCursor += T;
          const lp = globalThis.__makeChunkLogp(T, startFrame, globalThis.__streamPattern);
          const enc = new Float32Array(T * ${D_MODEL});
          const origLpSlice = lp.slice.bind(lp);
          lp.slice = (...args) => {
            globalThis.__lpSliceCalls++;
            return origLpSlice(...args);
          };
          const origEncSlice = enc.slice.bind(enc);
          enc.slice = (...args) => {
            globalThis.__encSliceCalls++;
            return origEncSlice(...args);
          };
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
        globalThis.__offlineCalls++;
        const frames = feeds.feats.dims[1];
        const T = Math.max(4, Math.floor(frames / 4));
        const lp = globalThis.__makeChunkLogp(T, 0, {});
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

const MOCK_GGUF_SOURCE = `
export async function preloadShrotaWasm() { return { ready: true }; }
export async function createShrotaConformerSession() {
  return {
    backend: "gguf-wasm",
    dModel: ${D_MODEL},
    runOffline(_mel, frames) {
      globalThis.__offlineCalls++;
      const T = Math.max(4, Math.floor(frames / 4));
      const lp = globalThis.__makeChunkLogp(T, 0, {});
      const encData = new Float32Array(T * ${D_MODEL});
      return { lp, T, encHidden: { data: encData, dims: [1, T, ${D_MODEL}] } };
    },
    streamReset() {
      globalThis.__streamFrameCursor = 0;
    },
    streamStep(_mel, frames) {
      const T = Math.max(1, Math.floor(frames / 4));
      const startFrame = globalThis.__streamFrameCursor;
      globalThis.__streamFrameCursor += T;
      const lp = globalThis.__makeChunkLogp(T, startFrame, globalThis.__streamPattern);
      const encData = new Float32Array(T * ${D_MODEL});
      const origLpSlice = lp.slice.bind(lp);
      lp.slice = (...args) => {
        globalThis.__lpSliceCalls++;
        return origLpSlice(...args);
      };
      const origEncSlice = encData.slice.bind(encData);
      encData.slice = (...args) => {
        globalThis.__encSliceCalls++;
        return origEncSlice(...args);
      };
      return { lp, T, encHidden: { data: encData, dims: [1, T, ${D_MODEL}] } };
    },
    release() {},
  };
}
export async function createShrotaAedSession() {
  return {
    scoreAed(_encData, T, _ysIn, _ysMask, N, S) {
      globalThis.__aedCalls.push({ backend: "gguf", T, N, S });
      const scores = new Float32Array(N);
      for (let i = 0; i < N; i++) scores[i] = i === 1 ? -0.5 : -10.0;
      return scores;
    },
    release() {},
  };
}
`;

const HOOK_SOURCE = `
export async function resolve(specifier, context, nextResolve) {
  if (specifier.endsWith("/vendor/ort.wasm.min.mjs") || specifier === "../vendor/ort.wasm.min.mjs") {
    return { url: "mock:ort-seg-rescore", shortCircuit: true };
  }
  if (specifier === "./gguf_session.js" || specifier.endsWith("/js/gguf_session.js")) {
    return { url: "mock:gguf-seg-rescore", shortCircuit: true };
  }
  return nextResolve(specifier, context);
}
export async function load(url, context, nextLoad) {
  if (url === "mock:ort-seg-rescore") {
    return { format: "module", source: ${JSON.stringify(MOCK_ORT_SOURCE)}, shortCircuit: true };
  }
  if (url === "mock:gguf-seg-rescore") {
    return { format: "module", source: ${JSON.stringify(MOCK_GGUF_SOURCE)}, shortCircuit: true };
  }
  return nextLoad(url, context);
}
`;

register(`data:text/javascript,${encodeURIComponent(HOOK_SOURCE)}`);

globalThis.__makeChunkLogp = makeChunkLogp;
globalThis.__aedCalls = [];
globalThis.__offlineCalls = 0;
globalThis.__lpSliceCalls = 0;
globalThis.__encSliceCalls = 0;
globalThis.__streamFrameCursor = 0;
globalThis.__streamPattern = {};

const posted = [];
globalThis.self = {
  postMessage(msg) {
    posted.push(msg);
  },
  onmessage: null,
};

const { clearLMCache } = await import("../js/lm.js");
const { handleWorkerMessage, clearTiers, resetWasmPrefetch } = await import(
  "../js/asr-worker.js"
);
const { Shrota } = await import("../js/engine.js");

const VALID_LM_GZ = zlib.gzipSync(
  Buffer.from(
    JSON.stringify({
      order: 3,
      D: 0.5,
      V: 4,
      N: 20,
      words: ["नेपाल", "नेपाली", "छ", "राम्रो"],
      uni: [6, 6, 5, 3],
      bc: [], bt: [], bn: [], bo: [0], bw: [], bk: [],
      tc: [], tt: [], tn: [], to: [0], tw: [], tk: [],
    }),
    "utf8"
  )
);

function makeBytes(prefix, size = 64) {
  const buf = new Uint8Array(size);
  buf.set(new TextEncoder().encode(prefix).subarray(0, size), 0);
  return buf;
}

function makeMockGguf(size = 64) {
  const buf = new Uint8Array(size);
  const dv = new DataView(buf.buffer);
  dv.setUint32(0, 0x46554747, true);
  dv.setUint32(4, 3, true);
  return buf;
}

function createFixtureFetch({ includeGguf = true, includeAed = true } = {}) {
  const meta = {
    label: "Test Swara Segmented",
    onnx: ["model.int8.onnx"],
    stream_onnx: ["model.stream.int8.onnx"],
    ...(includeAed ? { aed_onnx: ["aed_rescorer.int8.onnx"] } : {}),
    ...(includeGguf ? { gguf_file: "model.q8_0.gguf", ...(includeAed ? { aed_gguf: "aed.q8_0.gguf" } : {}) } : {}),
    lm_file: "lm.json.gz",
    alpha: 0.25,
    beta: 2.0,
    aed_lambda: 0.35,
    aed_nbest: 4,
    aed_max_len: AED_MAX_LEN,
    stream_cfg: {
      chunk_frames: 8,
      d_model: D_MODEL,
      n_layers: 1,
      n_heads: 1,
      d_head: D_MODEL,
      max_cache_len: 32,
      conv_kernel: 3,
      n_mels: 80,
    },
  };
  const cmvn = { mean: new Array(80).fill(0), std: new Array(80).fill(1) };
  const tokenizer = { pieces: ["<blk>", "▁नेपाल", "▁नेपाली", "▁छ", "▁राम्रो"] };

  return async (url) => {
    const s = String(url);
    if (s.endsWith("meta.json")) return { ok: true, status: 200, headers: new Headers(), async json() { return meta; } };
    if (s.endsWith("cmvn.json")) return { ok: true, status: 200, headers: new Headers(), async json() { return cmvn; } };
    if (s.endsWith("tokenizer.json")) return { ok: true, status: 200, headers: new Headers(), async json() { return tokenizer; } };
    if (s.endsWith("lm.json.gz")) {
      const u8 = new Uint8Array(VALID_LM_GZ);
      return { ok: true, status: 200, headers: new Headers({ "content-length": String(u8.byteLength) }), body: null, async arrayBuffer() { return u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength); } };
    }
    if (s.endsWith("model.q8_0.gguf") && includeGguf) {
      const u8 = makeMockGguf();
      return { ok: true, status: 200, headers: new Headers({ "content-length": String(u8.byteLength) }), body: null, async arrayBuffer() { return u8.buffer; } };
    }
    if (s.endsWith("aed.q8_0.gguf") && includeGguf && includeAed) {
      const u8 = makeMockGguf();
      return { ok: true, status: 200, headers: new Headers({ "content-length": String(u8.byteLength) }), body: null, async arrayBuffer() { return u8.buffer; } };
    }
    if (s.endsWith("aed_rescorer.int8.onnx") && includeAed) {
      const u8 = makeBytes("ONNX_AED");
      return { ok: true, status: 200, headers: new Headers({ "content-length": String(u8.byteLength) }), body: null, async arrayBuffer() { return u8.buffer; } };
    }
    if (s.endsWith("model.stream.int8.onnx")) {
      const u8 = makeBytes("ONNX_STREAM");
      return { ok: true, status: 200, headers: new Headers({ "content-length": String(u8.byteLength) }), body: null, async arrayBuffer() { return u8.buffer; } };
    }
    if (s.endsWith("model.int8.onnx")) {
      const u8 = makeBytes("ONNX_OFFLINE");
      return { ok: true, status: 200, headers: new Headers({ "content-length": String(u8.byteLength) }), body: null, async arrayBuffer() { return u8.buffer; } };
    }
    return { ok: false, status: 404, headers: new Headers() };
  };
}

let rpcSeq = 1;
async function rpc(payload) {
  const id = rpcSeq++;
  await handleWorkerMessage({ data: { ...payload, id }, ports: [] });
  const resp = posted.find((m) => m.type === "response" && m.id === id);
  assert.ok(resp, `Missing response for id=${id}`);
  return resp;
}

function makeChunkPcm(samples = 5120) {
  const w = new Float32Array(samples);
  for (let i = 0; i < samples; i++) w[i] = 0.1 * Math.sin((2 * Math.PI * 220 * i) / 16000);
  return w;
}

async function pushDurationSec(sec) {
  const chunkSamples = 5120; // 320 ms
  const totalChunks = Math.ceil((sec * 16000) / chunkSamples);
  const chunk = makeChunkPcm(chunkSamples);
  for (let i = 0; i < totalChunks; i++) {
    await handleWorkerMessage({
      data: { type: "audio-chunk", pcm: chunk, finalChunk: i === totalChunks - 1 },
    });
  }
}

test("default startStream (retainStreamTensors: false) retains 0 lp and encHidden chunks over 10-minute stateful stream", async () => {
  clearTiers();
  clearLMCache();
  resetWasmPrefetch();
  globalThis.__aedCalls = [];
  globalThis.__offlineCalls = 0;
  globalThis.__lpSliceCalls = 0;
  globalThis.__encSliceCalls = 0;
  globalThis.__streamFrameCursor = 0;
  globalThis.__streamPattern = {};

  const origFetch = globalThis.fetch;
  globalThis.fetch = createFixtureFetch({ includeGguf: true, includeAed: true });
  try {
    const tierKey = "http://localhost/swara_default_10min/";
    const loadRes = await rpc({ type: "load", tierKey, baseUrl: tierKey, pageBase: "http://localhost/", loadLm: true, preferGguf: true });
    assert.equal(loadRes.ok, true);

    const startRes = await rpc({ type: "start-stream", tierKey, useStreaming: true, livePreview: true });
    assert.equal(startRes.ok, true);
    assert.equal(startRes.data.streamingMode, "stateful");

    // Stream 600 seconds (10 minutes)
    await pushDurationSec(600);

    const stopRes = await rpc({ type: "stop-stream", mode: "greedy", finalize: false });
    assert.equal(stopRes.ok, true);
    assert.equal(globalThis.__lpSliceCalls, 0, "must not clone lp when retainStreamTensors is false");
    assert.equal(globalThis.__encSliceCalls, 0, "must not clone encHidden when retainStreamTensors is false");
    assert.equal(stopRes.data.stats.peakStreamFrames, 0);
    assert.equal(stopRes.data.stats.streamSegmentsRescored, 0);
    assert.equal(stopRes.data.result.mode, "streaming-greedy");
    await rpc({ type: "dispose", tierKey });
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("opt-in retainStreamTensors segments 120s and 300s streams into <=22s windows with 0 AED truncation and bounded memory", async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = createFixtureFetch({ includeGguf: true, includeAed: true });
  try {
    for (const [durationSec, pattern] of [
      [120, {}], // continuous speech -> hits 22 s cap
      [300, { pauseEveryFrames: 120, pauseLenFrames: 20 }], // periodic silence pauses
    ]) {
      clearTiers();
      clearLMCache();
      resetWasmPrefetch();
      globalThis.__aedCalls = [];
      globalThis.__offlineCalls = 0;
      globalThis.__lpSliceCalls = 0;
      globalThis.__encSliceCalls = 0;
      globalThis.__streamFrameCursor = 0;
      globalThis.__streamPattern = pattern;

      const tierKey = `http://localhost/swara_seg_${durationSec}/`;
      const loadRes = await rpc({ type: "load", tierKey, baseUrl: tierKey, pageBase: "http://localhost/", loadLm: true, preferGguf: true });
      assert.equal(loadRes.ok, true);

      const startRes = await rpc({
        type: "start-stream",
        tierKey,
        useStreaming: true,
        livePreview: true,
        retainStreamTensors: true,
      });
      assert.equal(startRes.ok, true);
      assert.equal(startRes.data.streamingMode, "stateful");

      await pushDurationSec(durationSec);

      const stopRes = await rpc({ type: "stop-stream", mode: "beam", finalize: false });
      assert.equal(stopRes.ok, true, `stop-stream failed: ${stopRes.error}`);
      assert.equal(stopRes.data.result.mode, "beam+LM+rescorer");
      assert.equal(globalThis.__offlineCalls, 0, "must not re-encode offline when retainStreamTensors is true");
      assert.ok(globalThis.__aedCalls.length >= Math.floor(durationSec / 22), `expected multiple segmented AED calls for ${durationSec}s, got ${globalThis.__aedCalls.length}`);
      for (const call of globalThis.__aedCalls) {
        assert.ok(call.T <= MAX_STREAM_SEG_FRAMES, `AED segment T=${call.T} exceeded ${MAX_STREAM_SEG_FRAMES}`);
        assert.ok(call.S < AED_MAX_LEN, `AED hypothesis S=${call.S} hit/exceeded aed_max_len=${AED_MAX_LEN}`);
      }
      assert.ok(
        stopRes.data.stats.peakStreamFrames <= 2 * MAX_STREAM_SEG_FRAMES,
        `peakStreamFrames=${stopRes.data.stats.peakStreamFrames} exceeded 2 * ${MAX_STREAM_SEG_FRAMES}`
      );
      assert.ok(stopRes.data.result.devanagari.includes("नेपाली"), "AED rescorer selection must be reflected in joined transcript");
      // Tail text must be present: word count scales with duration, not capped at 85.3s
      const wordCount = stopRes.data.result.devanagari.split(/\s+/).filter(Boolean).length;
      assert.ok(wordCount > 100, `expected >100 words across ${durationSec}s stream, got ${wordCount}`);

      await rpc({ type: "dispose", tierKey });
    }
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("opt-in retainStreamTensors falls back cleanly to beam+LM when AED is unavailable", async () => {
  clearTiers();
  clearLMCache();
  resetWasmPrefetch();
  globalThis.__aedCalls = [];
  globalThis.__offlineCalls = 0;
  globalThis.__streamFrameCursor = 0;
  globalThis.__streamPattern = { pauseEveryFrames: 100, pauseLenFrames: 20 };

  const origFetch = globalThis.fetch;
  globalThis.fetch = createFixtureFetch({ includeGguf: false, includeAed: false });
  try {
    const tierKey = "http://localhost/swara_no_aed/";
    const loadRes = await rpc({ type: "load", tierKey, baseUrl: tierKey, pageBase: "http://localhost/", loadLm: true, preferGguf: false });
    assert.equal(loadRes.ok, true);

    await rpc({ type: "start-stream", tierKey, useStreaming: true, livePreview: true, retainStreamTensors: true });
    await pushDurationSec(30);
    const stopRes = await rpc({ type: "stop-stream", mode: "beam", finalize: false });
    assert.equal(stopRes.ok, true);
    assert.equal(stopRes.data.result.mode, "beam+LM");
    assert.equal(globalThis.__offlineCalls, 0);
    assert.ok(stopRes.data.stats.streamSegmentsRescored >= 2);
    assert.ok(stopRes.data.result.devanagari.length > 0);
    await rpc({ type: "dispose", tierKey });
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("stopStream with finalize: false without retainStreamTensors falls back safely to segmented offline rescoring", async () => {
  clearTiers();
  clearLMCache();
  resetWasmPrefetch();
  globalThis.__aedCalls = [];
  globalThis.__offlineCalls = 0;
  globalThis.__lpSliceCalls = 0;
  globalThis.__encSliceCalls = 0;
  globalThis.__streamFrameCursor = 0;
  globalThis.__streamPattern = {};

  const origFetch = globalThis.fetch;
  globalThis.fetch = createFixtureFetch({ includeGguf: true, includeAed: true });
  try {
    const tierKey = "http://localhost/swara_fallback_offline/";
    await rpc({ type: "load", tierKey, baseUrl: tierKey, pageBase: "http://localhost/", loadLm: true, preferGguf: true });
    await rpc({ type: "start-stream", tierKey, useStreaming: true, livePreview: true });
    await pushDurationSec(3);
    const stopRes = await rpc({ type: "stop-stream", mode: "beam", finalize: false });
    assert.equal(stopRes.ok, true);
    assert.equal(globalThis.__lpSliceCalls, 0);
    assert.equal(globalThis.__encSliceCalls, 0);
    assert.equal(stopRes.data.stats.peakStreamFrames, 0);
    assert.equal(globalThis.__offlineCalls, 1);
    assert.equal(stopRes.data.result.mode, "beam+LM+rescorer");
    await rpc({ type: "dispose", tierKey });
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("Shrota.prototype.startStream forwards retainStreamTensors (default false, opt-in true)", async () => {
  const origWorker = globalThis.Worker;
  const sent = [];
  globalThis.Worker = class MockWorker {
    constructor() { this.onmessage = null; this.onerror = null; }
    postMessage(msg) {
      sent.push(msg);
      queueMicrotask(() => {
        this.onmessage?.({ data: { type: "response", id: msg.id, ok: true, data: { streamingMode: "stateful" } } });
      });
    }
    terminate() {}
  };
  try {
    const engine = new Shrota("tier-optin", { meta: {}, hasStreaming: true });
    await engine.startStream();
    assert.equal(sent.at(-1).type, "start-stream");
    assert.equal(sent.at(-1).retainStreamTensors, false);
    await engine.stopStream({ finalize: false });

    await engine.startStream({ retainStreamTensors: true });
    assert.equal(sent.at(-1).type, "start-stream");
    assert.equal(sent.at(-1).retainStreamTensors, true);
    await engine.stopStream({ finalize: false });
  } finally {
    if (origWorker === undefined) delete globalThis.Worker;
    else globalThis.Worker = origWorker;
  }
});
