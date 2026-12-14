import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "../vendor/ort.wasm.min.mjs";
import { handleWorkerMessage, clearTiers, resetWasmPrefetch } from "../js/asr-worker.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const WASM_BYTES = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
const MODEL_BYTES = new Uint8Array([1, 2, 3, 4]);
const META_JSON = {
  label: "Test Tiny",
  type: "conformer-ctc",
  size_mb: 1,
  parts: ["model.int8.onnx"],
  lm_url: "model_tiny_v8/lm.bin.gz",
};
const TOK_JSON = { pieces: ["<blk>", "\u2581", "क"] };
const CMVN_JSON = { mean: new Array(80).fill(0), std: new Array(80).fill(1) };

function jsonResponse(obj, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers(),
    async json() {
      return obj;
    },
  };
}

function bytesResponse(u8, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers({ "content-length": String(u8.byteLength) }),
    body: null,
    async arrayBuffer() {
      return u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
    },
  };
}

function installSelfHarness() {
  const messages = [];
  globalThis.self = {
    postMessage(msg) {
      messages.push(msg);
    },
  };
  return messages;
}

async function sendLoad(id, tierKey = "http://localhost/model_tiny_v8/") {
  const messages = installSelfHarness();
  await handleWorkerMessage({
    data: {
      id,
      type: "load",
      tierKey,
      baseUrl: tierKey,
      pageBase: "http://localhost/",
    },
  });
  const resp = messages.find((m) => m.type === "response" && m.id === id);
  assert.ok(resp, `expected response message for id=${id}`);
  return { resp, messages };
}

async function testParallelPrefetchOrderingAndCleanup() {
  clearTiers();
  resetWasmPrefetch();

  const fetchOrder = [];
  let wasmFetchCount = 0;
  let releaseMeta;
  const metaGate = new Promise((r) => {
    releaseMeta = r;
  });

  const origFetch = globalThis.fetch;
  const origCreate = ort.InferenceSession.create;
  const observedWasmBinaryDuringCreate = [];

  try {
    globalThis.fetch = async (url) => {
      const s = String(url);
      fetchOrder.push(s);
      if (s.endsWith("ort-wasm-simd-threaded.wasm")) {
        wasmFetchCount++;
        return bytesResponse(WASM_BYTES);
      }
      if (s.endsWith("meta.json")) {
        await metaGate;
        return jsonResponse(META_JSON);
      }
      if (s.endsWith("tokenizer.json")) return jsonResponse(TOK_JSON);
      if (s.endsWith("cmvn.json")) return jsonResponse(CMVN_JSON);
      if (s.endsWith("model.int8.onnx")) return bytesResponse(MODEL_BYTES);
      if (s.endsWith("lm.bin.gz")) return { ok: false, status: 404, headers: new Headers() };
      throw new Error("Unexpected fetch: " + s);
    };

    ort.InferenceSession.create = async () => {
      observedWasmBinaryDuringCreate.push(ort.env.wasm.wasmBinary);
      return { run: async () => ({}) };
    };

    const loadPromise = sendLoad(1);
    // Allow synchronous start of loadTier to initiate fetches before meta.json resolves
    await Promise.resolve();

    const wasmIdx = fetchOrder.findIndex((u) => u.endsWith("ort-wasm-simd-threaded.wasm"));
    const metaIdx = fetchOrder.findIndex((u) => u.endsWith("meta.json"));
    const modelIdx = fetchOrder.findIndex((u) => u.endsWith("model.int8.onnx"));

    assert.ok(
      wasmIdx >= 0,
      "REGRESSION: ort-wasm-simd-threaded.wasm must be fetched at the start of loadTier"
    );
    assert.ok(
      metaIdx >= 0 && wasmIdx <= metaIdx,
      `REGRESSION: WASM prefetch (idx ${wasmIdx}) must start concurrently with or before meta.json (idx ${metaIdx})`
    );
    assert.equal(
      modelIdx,
      -1,
      "model.int8.onnx must not have started while meta.json is still pending, proving WASM prefetch runs before fetchParts"
    );

    releaseMeta();
    const { resp } = await loadPromise;
    assert.equal(resp.ok, true, `loadTier failed: ${resp.error}`);
    assert.equal(wasmFetchCount, 1, "WASM binary should be fetched exactly once");
    assert.equal(observedWasmBinaryDuringCreate.length, 1);
    assert.ok(
      observedWasmBinaryDuringCreate[0] instanceof ArrayBuffer,
      "ort.env.wasm.wasmBinary must be an ArrayBuffer during first InferenceSession.create"
    );
    assert.equal(
      observedWasmBinaryDuringCreate[0].byteLength,
      WASM_BYTES.byteLength,
      "ort.env.wasm.wasmBinary byteLength must match prefetched WASM"
    );
    assert.equal(
      ort.env.wasm.wasmBinary,
      undefined,
      "ort.env.wasm.wasmBinary must be cleared to undefined after session creation"
    );

    // Loading a second tier must NOT re-fetch WASM or set wasmBinary again
    const { resp: resp2 } = await sendLoad(2, "http://localhost/model_second/");
    assert.equal(resp2.ok, true);
    assert.equal(wasmFetchCount, 1, "subsequent tier load must not re-fetch WASM binary");
    assert.equal(
      observedWasmBinaryDuringCreate[1],
      undefined,
      "ort.env.wasm.wasmBinary must stay undefined once runtime is initialized"
    );
    assert.equal(ort.env.wasm.wasmBinary, undefined);

    console.log("PASS: parallel WASM prefetch ordering, wasmBinary assignment, GC cleanup, and reuse");
  } finally {
    globalThis.fetch = origFetch;
    ort.InferenceSession.create = origCreate;
  }
}

async function testConcurrentLoadTierSingleton() {
  clearTiers();
  resetWasmPrefetch();

  let wasmFetchCount = 0;
  let releaseWasm;
  const wasmGate = new Promise((r) => {
    releaseWasm = r;
  });

  const origFetch = globalThis.fetch;
  const origCreate = ort.InferenceSession.create;

  try {
    globalThis.fetch = async (url) => {
      const s = String(url);
      if (s.endsWith("ort-wasm-simd-threaded.wasm")) {
        wasmFetchCount++;
        await wasmGate;
        return bytesResponse(WASM_BYTES);
      }
      if (s.endsWith("meta.json")) return jsonResponse(META_JSON);
      if (s.endsWith("tokenizer.json")) return jsonResponse(TOK_JSON);
      if (s.endsWith("cmvn.json")) return jsonResponse(CMVN_JSON);
      if (s.endsWith("model.int8.onnx")) return bytesResponse(MODEL_BYTES);
      if (s.endsWith("lm.bin.gz")) return { ok: false, status: 404, headers: new Headers() };
      throw new Error("Unexpected fetch: " + s);
    };

    ort.InferenceSession.create = async () => ({ run: async () => ({}) });

    const messages = installSelfHarness();
    const p1 = handleWorkerMessage({
      data: { id: 10, type: "load", tierKey: "http://localhost/tier_a/", baseUrl: "http://localhost/tier_a/", pageBase: "http://localhost/" },
    });
    const p2 = handleWorkerMessage({
      data: { id: 11, type: "load", tierKey: "http://localhost/tier_b/", baseUrl: "http://localhost/tier_b/", pageBase: "http://localhost/" },
    });

    await Promise.resolve();
    assert.equal(wasmFetchCount, 1, "concurrent loadTier calls must share a single WASM prefetch");

    releaseWasm();
    await Promise.all([p1, p2]);

    const r1 = messages.find((m) => m.type === "response" && m.id === 10);
    const r2 = messages.find((m) => m.type === "response" && m.id === 11);
    assert.equal(r1?.ok, true);
    assert.equal(r2?.ok, true);
    assert.equal(wasmFetchCount, 1, "concurrent loadTier calls must fetch WASM at most once");
    assert.equal(ort.env.wasm.wasmBinary, undefined);

    console.log("PASS: concurrent loadTier singleton WASM prefetch guard");
  } finally {
    globalThis.fetch = origFetch;
    ort.InferenceSession.create = origCreate;
  }
}

async function testPrefetchFailureFallsBackToWasmPaths() {
  clearTiers();
  resetWasmPrefetch();

  const origFetch = globalThis.fetch;
  const origCreate = ort.InferenceSession.create;
  const origWarn = console.warn;
  const warnings = [];
  let wasmFetchAttempts = 0;
  let wasmBinarySeenOnCreate = "sentinel";

  try {
    console.warn = (...args) => warnings.push(args.join(" "));

    // Case 1: Non-OK HTTP 500 on WASM prefetch -> falls back to wasmPaths and still succeeds
    globalThis.fetch = async (url) => {
      const s = String(url);
      if (s.endsWith("ort-wasm-simd-threaded.wasm")) {
        wasmFetchAttempts++;
        return { ok: false, status: 500, headers: new Headers() };
      }
      if (s.endsWith("meta.json")) return jsonResponse(META_JSON);
      if (s.endsWith("tokenizer.json")) return jsonResponse(TOK_JSON);
      if (s.endsWith("cmvn.json")) return jsonResponse(CMVN_JSON);
      if (s.endsWith("model.int8.onnx")) return bytesResponse(MODEL_BYTES);
      if (s.endsWith("lm.bin.gz")) return { ok: false, status: 404, headers: new Headers() };
      throw new Error("Unexpected fetch: " + s);
    };

    ort.InferenceSession.create = async () => {
      wasmBinarySeenOnCreate = ort.env.wasm.wasmBinary;
      return { run: async () => ({}) };
    };

    const { resp } = await sendLoad(20);
    assert.equal(resp.ok, true, `expected fallback loadTier to succeed, got: ${resp.error}`);
    assert.equal(wasmBinarySeenOnCreate, undefined, "wasmBinary must remain undefined on prefetch HTTP failure");
    assert.equal(ort.env.wasm.wasmBinary, undefined);
    assert.ok(warnings.some((w) => w.includes("WASM prefetch failed")), "expected warning logged on prefetch failure");

    // Case 2: Network error + loadTier failure clears cached promise so retry re-attempts WASM prefetch
    clearTiers();
    resetWasmPrefetch();
    warnings.length = 0;
    wasmFetchAttempts = 0;
    let failAttempt = true;

    globalThis.fetch = async (url) => {
      const s = String(url);
      if (s.endsWith("ort-wasm-simd-threaded.wasm")) {
        wasmFetchAttempts++;
        if (failAttempt) throw new Error("Simulated offline error");
        return bytesResponse(WASM_BYTES);
      }
      if (s.endsWith("meta.json")) return jsonResponse(META_JSON);
      if (s.endsWith("tokenizer.json")) {
        if (failAttempt) return { ok: false, status: 503, headers: new Headers() };
        return jsonResponse(TOK_JSON);
      }
      if (s.endsWith("cmvn.json")) return jsonResponse(CMVN_JSON);
      if (s.endsWith("model.int8.onnx")) return bytesResponse(MODEL_BYTES);
      if (s.endsWith("lm.bin.gz")) return { ok: false, status: 404, headers: new Headers() };
      throw new Error("Unexpected fetch: " + s);
    };

    const first = await sendLoad(21);
    assert.equal(first.resp.ok, false, "first attempt should fail due to tokenizer 503");
    assert.equal(wasmFetchAttempts, 1);

    failAttempt = false;
    wasmBinarySeenOnCreate = undefined;
    const retry = await sendLoad(22);
    assert.equal(retry.resp.ok, true, `retry should succeed, got: ${retry.resp.error}`);
    assert.equal(wasmFetchAttempts, 2, "failed WASM prefetch promise must be cleared so retry fetches again");
    assert.ok(wasmBinarySeenOnCreate instanceof ArrayBuffer, "retry should use newly prefetched wasmBinary");
    assert.equal(ort.env.wasm.wasmBinary, undefined);

    console.log("PASS: WASM prefetch HTTP/network failure fallback and retry recovery");
  } finally {
    globalThis.fetch = origFetch;
    ort.InferenceSession.create = origCreate;
    console.warn = origWarn;
  }
}

function testConstraintsAndParity() {
  const asrWorker = fs.readFileSync(path.join(ROOT, "js/asr-worker.js"), "utf8");
  assert.equal(ort.env.wasm.numThreads, 1, "non-isolated hosts must use a single WASM thread");
  assert.ok(asrWorker.includes("ort.env.wasm.proxy = false"), "must keep proxy = false");
  assert.ok(asrWorker.includes("prefetchWasmBinary()"), "must call prefetchWasmBinary()");

  console.log("PASS: GitHub Pages WASM prefetch constraints");
}

async function main() {
  await testParallelPrefetchOrderingAndCleanup();
  await testConcurrentLoadTierSingleton();
  await testPrefetchFailureFallsBackToWasmPaths();
  testConstraintsAndParity();
}

main();
