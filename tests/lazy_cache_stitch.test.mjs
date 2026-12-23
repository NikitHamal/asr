import assert from "node:assert/strict";
import fs from "node:fs";
import { createHash } from "node:crypto";
import http from "node:http";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import * as ort from "../vendor/ort.wasm.min.mjs";
import { clearLMCache, SHROTA_CACHE_NAME } from "../js/lm.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

function readWav16k(filePath) {
  const buf = fs.readFileSync(filePath);
  let off = 12;
  while (off < buf.length) {
    const id = buf.toString("ascii", off, off + 4);
    const sz = buf.readUInt32LE(off + 4);
    if (id === "data") {
      const n = sz / 2;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = buf.readInt16LE(off + 8 + i * 2) / 32768;
      return out;
    }
    off += 8 + sz + (sz & 1);
  }
  throw new Error("missing WAV data chunk");
}

function createMemoryCacheStorage() {
  const buckets = new Map();
  return {
    buckets,
    async open(name) {
      if (!buckets.has(name)) buckets.set(name, new Map());
      const store = buckets.get(name);
      return {
        async match(key) {
          const entry = store.get(String(key));
          if (!entry) return undefined;
          return new Response(entry.bytes.slice(), {
            status: 200,
            headers: { "Content-Length": String(entry.bytes.byteLength) },
          });
        },
        async put(key, resp) {
          const ab = await resp.arrayBuffer();
          store.set(String(key), { bytes: new Uint8Array(ab) });
        },
        async delete(key, { ignoreSearch = false } = {}) {
          const base = (k) => (ignoreSearch ? String(k).split("?")[0] : String(k));
          const old = [...store.keys()].filter((k) => base(k) === base(key));
          for (const k of old) store.delete(k);
          return old.length > 0;
        },
      };
    },
  };
}

function startFixtureServer(rootDir, { slowPaths = new Map() } = {}) {
  const requests = [];
  const server = http.createServer((req, res) => {
    const urlPath = (req.url || "/").split("?")[0];
    requests.push({ method: req.method, path: urlPath });
    const full = path.join(rootDir, urlPath);
    if (!full.startsWith(rootDir) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.writeHead(404);
      res.end("Not Found");
      return;
    }
    const stat = fs.statSync(full);
    const delayMs = slowPaths.get(urlPath) || 0;
    if (delayMs > 0) {
      res.writeHead(200, { "Content-Length": stat.size });
      // Send a tiny first chunk, then stall until closed or delay elapses
      const fd = fs.openSync(full, "r");
      const first = Buffer.alloc(Math.min(4096, stat.size));
      fs.readSync(fd, first, 0, first.length, 0);
      fs.closeSync(fd);
      res.write(first);
      const timer = setTimeout(() => {
        if (!res.writableEnded) {
          fs.createReadStream(full, { start: first.length }).pipe(res);
        }
      }, delayMs);
      req.on("close", () => clearTimeout(timer));
      return;
    }
    res.writeHead(200, { "Content-Length": stat.size });
    if (req.method === "HEAD") {
      res.end();
      return;
    }
    fs.createReadStream(full).pipe(res);
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      resolve({
        origin: `http://127.0.0.1:${port}/`,
        requests,
        close: () => new Promise((r) => server.close(r)),
      });
    });
  });
}

const posted = [];
globalThis.self = {
  postMessage(msg) {
    posted.push(msg);
  },
  onmessage: null,
};

const { handleWorkerMessage, clearTiers } = await import("../js/asr-worker.js");
// The worker loads ORT from a CDN, but Node only imports file: and data: URLs.
ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;

let nextId = 1;
async function rpc(payload, ports = []) {
  const id = nextId++;
  const startIdx = posted.length;
  await handleWorkerMessage({ data: { ...payload, id }, ports });
  const events = posted.slice(startIdx);
  const resp = events.find((m) => m.type === "response" && m.id === id);
  assert.ok(resp, `missing response for ${payload.type}`);
  return { resp, events, id };
}

test("both models version the LM cache with the shipped file digest", () => {
  const digest = createHash("sha256").update(fs.readFileSync(path.join(ROOT, "model_tiny_v8/lm.bin.gz"))).digest("hex");
  for (const dir of ["model_tiny_v8", "model_tiny_v85"]) {
    const meta = JSON.parse(fs.readFileSync(path.join(ROOT, dir, "meta.json")));
    assert.equal(meta.lm_version, "sha256-" + digest);
  }
});

test("lazy LM: Greedy load makes zero LM requests; Beam + LM fetches LM on demand with byte progress", async () => {
  clearTiers();
  clearLMCache();
  const origCaches = globalThis.caches;
  delete globalThis.caches;
  const srv = await startFixtureServer(ROOT);
  try {
    const baseUrl = `${srv.origin}model_tiny_v8/`;
    const tierKey = "lazy_lm_test";

    // 1. Default load must NOT request lm.bin.gz or lm.json.gz
    const load = await rpc({ type: "load", tierKey, baseUrl, pageBase: srv.origin });
    assert.equal(load.resp.ok, true, load.resp.error);
    assert.equal(load.resp.data.lmReady, false);
    assert.equal(
      srv.requests.some((r) => r.path.includes("lm.")),
      false,
      "Greedy load must download zero bytes from LM"
    );

    // 2. Greedy transcription must NOT request LM
    const wav = readWav16k(path.join(ROOT, "samples/test_slr54_03.wav"));
    const greedyRes = await rpc({ type: "transcribe", tierKey, wave: wav, opts: { mode: "greedy" } });
    assert.equal(greedyRes.resp.ok, true, greedyRes.resp.error);
    assert.equal(greedyRes.resp.data.mode, "greedy");
    assert.equal(
      srv.requests.some((r) => r.path.includes("lm.")),
      false,
      "Greedy transcription must not request LM"
    );

    // 3. Beam + LM transcription lazily fetches LM with byte-progress status updates
    const beamRes = await rpc({ type: "transcribe", tierKey, wave: wav, opts: { mode: "beam" } });
    assert.equal(beamRes.resp.ok, true, beamRes.resp.error);
    assert.equal(beamRes.resp.data.mode, "beam+LM");
    await rpc({ type: "dispose", tierKey });
    const switched = await rpc({ type: "load", tierKey: "other", baseUrl: srv.origin + "model_tiny_v85/", pageBase: srv.origin, loadLm: true });
    assert.equal(switched.resp.data.lmReady, true);
    await rpc({ type: "dispose", tierKey: "other" });
    assert.equal(
      srv.requests.filter((r) => r.path === "/model_tiny_v8/lm.bin.gz").length,
      1,
      "Beam + LM should fetch lm.bin.gz once on demand"
    );
    const statuses = beamRes.events.filter((e) => e.type === "status").map((e) => e.text);
    assert.ok(
      statuses.some((s) => /Downloading language model.*\d+\s*\/\s*\d+\s*MB/.test(s)),
      `expected LM byte-progress status, got: ${JSON.stringify(statuses)}`
    );
  } finally {
    globalThis.caches = origCaches;
    await srv.close();
  }
});

test("Cache API (shrota-v5) persists model.int8.onnx and lm.bin.gz across reloads and degrades gracefully when unavailable", async () => {
  clearTiers();
  clearLMCache();
  const origCaches = globalThis.caches;
  const memCaches = createMemoryCacheStorage();
  globalThis.caches = memCaches;
  const srv = await startFixtureServer(ROOT);
  try {
    const baseUrl = `${srv.origin}model_tiny_v8/`;
    const tierKey = "cache_api_test";
    const stale = `${baseUrl}model.int8.onnx?v=older-version`;
    await (await memCaches.open(SHROTA_CACHE_NAME)).put(stale, new Response(new Uint8Array(8)));

    // First load + LM load populates shrota-v5 cache
    const load1 = await rpc({ type: "load", tierKey, baseUrl, pageBase: srv.origin });
    assert.equal(load1.resp.ok, true, load1.resp.error);
    const lm1 = await rpc({ type: "load-lm", tierKey });
    assert.equal(lm1.resp.ok, true, lm1.resp.error);
    assert.equal(lm1.resp.data.lmReady, true);

    assert.equal(srv.requests.filter((r) => r.path === "/model_tiny_v8/model.int8.onnx").length, 1);
    assert.equal(srv.requests.filter((r) => r.path === "/model_tiny_v8/lm.bin.gz").length, 1);
    assert.ok(memCaches.buckets.has(SHROTA_CACHE_NAME), "expected shrota-v5 cache bucket");
    assert.equal(memCaches.buckets.get(SHROTA_CACHE_NAME).size, 2, "expected model and LM cached");
    assert.ok(!memCaches.buckets.get(SHROTA_CACHE_NAME).has(stale), "an older version of the model must not stay in the cache");

    // Simulate page reload by clearing in-memory caches
    clearTiers();
    clearLMCache();
    srv.requests.length = 0;

    const load2 = await rpc({ type: "load", tierKey, baseUrl, pageBase: srv.origin });
    assert.equal(load2.resp.ok, true, load2.resp.error);
    const lm2 = await rpc({ type: "load-lm", tierKey });
    assert.equal(lm2.resp.ok, true, lm2.resp.error);
    assert.equal(lm2.resp.data.lmReady, true);

    assert.equal(
      srv.requests.filter((r) => r.path === "/model_tiny_v8/model.int8.onnx").length,
      0,
      "reloaded acoustic model must be served from Cache API with zero network transfer"
    );
    assert.equal(
      srv.requests.filter((r) => r.path === "/model_tiny_v8/lm.bin.gz").length,
      0,
      "reloaded language model must be served from Cache API with zero network transfer"
    );

    // Graceful degradation when caches.open throws (e.g. private browsing)
    clearTiers();
    clearLMCache();
    srv.requests.length = 0;
    globalThis.caches = {
      async open() {
        throw new Error("SecurityError: caches unavailable");
      },
    };
    const load3 = await rpc({ type: "load", tierKey, baseUrl, pageBase: srv.origin });
    assert.equal(load3.resp.ok, true, load3.resp.error);
    assert.equal(srv.requests.filter((r) => r.path === "/model_tiny_v8/model.int8.onnx").length, 1);
  } finally {
    globalThis.caches = origCaches;
    await srv.close();
  }
});

test("AbortController cancels in-flight acoustic model and LM downloads cleanly and allows retry", async () => {
  clearTiers();
  clearLMCache();
  const origCaches = globalThis.caches;
  delete globalThis.caches;
  const slowPaths = new Map([
    ["/model_tiny_v8/model.int8.onnx", 10000],
    ["/model_tiny_v8/lm.bin.gz", 10000],
  ]);
  const srv = await startFixtureServer(ROOT, { slowPaths });
  try {
    const baseUrl = `${srv.origin}model_tiny_v8/`;
    const tierKey = "cancel_test";

    // 1. Start acoustic model load, then cancel it mid-stream
    const cancelLoadId = nextId++;
    const startIdx1 = posted.length;
    const loadPromise = handleWorkerMessage({
      data: { id: cancelLoadId, type: "load", tierKey, baseUrl, pageBase: srv.origin },
    });
    await new Promise((r) => setTimeout(r, 80));
    await handleWorkerMessage({ data: { type: "cancel", targetId: cancelLoadId, tierKey } });
    await loadPromise;
    const loadResp = posted.slice(startIdx1).find((m) => m.type === "response" && m.id === cancelLoadId);
    assert.equal(loadResp.ok, false);
    assert.equal(loadResp.aborted, true, "cancelled acoustic download must report aborted=true");

    // 2. Remove slow delay for acoustic model, retry load -> succeeds
    slowPaths.delete("/model_tiny_v8/model.int8.onnx");
    const retryLoad = await rpc({ type: "load", tierKey, baseUrl, pageBase: srv.origin });
    assert.equal(retryLoad.resp.ok, true, retryLoad.resp.error);

    // 3. Start LM download, then cancel it mid-stream
    const cancelLmId = nextId++;
    const startIdx2 = posted.length;
    const lmPromise = handleWorkerMessage({
      data: { id: cancelLmId, type: "load-lm", tierKey },
    });
    await new Promise((r) => setTimeout(r, 80));
    await handleWorkerMessage({ data: { type: "cancel", targetId: cancelLmId, tierKey } });
    await lmPromise;
    const lmResp = posted.slice(startIdx2).find((m) => m.type === "response" && m.id === cancelLmId);
    assert.equal(lmResp.ok, false);
    assert.equal(lmResp.aborted, true, "cancelled LM download must report aborted=true");

    // 4. Remove slow delay for LM, retry load-lm -> succeeds
    slowPaths.delete("/model_tiny_v8/lm.bin.gz");
    const retryLm = await rpc({ type: "load-lm", tierKey });
    assert.equal(retryLm.resp.ok, true, retryLm.resp.error);
    assert.equal(retryLm.resp.data.lmReady, true);
  } finally {
    globalThis.caches = origCaches;
    await srv.close();
  }
});

test("stitched sliding-window live preview retains words from first 10 seconds past 25 seconds", async () => {
  clearTiers();
  clearLMCache();
  const origCaches = globalThis.caches;
  delete globalThis.caches;
  const srv = await startFixtureServer(ROOT);
  try {
    const baseUrl = `${srv.origin}model_tiny_v8/`;
    const tierKey = "stitched_preview_test";
    const load = await rpc({ type: "load", tierKey, baseUrl, pageBase: srv.origin });
    assert.equal(load.resp.ok, true, load.resp.error);

    // Build a ~26s recording with clear pauses between real Nepali clips:
    // First clip (~3.8s): "धर्मशाला पनि बनाउन"
    const silence1s = new Float32Array(16000);
    const clip1 = readWav16k(path.join(ROOT, "samples/test_slr54_03.wav")); // 3.82s
    const clip2 = readWav16k(path.join(ROOT, "samples/test_slr54_04.wav")); // 3.30s
    const clip3 = readWav16k(path.join(ROOT, "samples/test_fleurs_00.wav")); // 8.70s
    const clip4 = readWav16k(path.join(ROOT, "samples/test_slr54_05.wav")); // 3.13s
    const clip5 = readWav16k(path.join(ROOT, "samples/test_cv17_07.wav")); // 3.24s
    const segments = [clip1, silence1s, clip2, silence1s, clip3, silence1s, clip4, silence1s, clip5];
    const totalLen = segments.reduce((s, a) => s + a.length, 0);
    assert.ok(totalLen >= 16000 * 25, `expected >= 25s audio, got ${totalLen / 16000}s`);

    const start = await rpc({ type: "start-stream", tierKey, useStreaming: false });
    assert.equal(start.resp.data.streamingMode, "sliding-window");

    // Push first 13 seconds, force sliding-window eval (triggers first low-energy commit)
    let pushed = 0;
    for (const seg of segments) {
      await handleWorkerMessage({ data: { type: "audio-chunk", pcm: seg, finalChunk: false } });
      pushed += seg.length;
      if (pushed >= 16000 * 12.5 && pushed < 16000 * 20) {
        const mid = await rpc({ type: "flush-sliding-window" });
        assert.equal(mid.resp.ok, true);
      }
    }

    // Force sliding-window eval at ~26s
    const finalPreview = await rpc({ type: "flush-sliding-window" });
    assert.equal(finalPreview.resp.ok, true);
    const previewText = finalPreview.resp.data.devanagari;
    assert.ok(
      previewText.includes("धर्मशाला"),
      `expected 26s stitched live preview to retain words from first 10s ("धर्मशाला"), got: "${previewText}"`
    );
    assert.ok(
      previewText.includes("मामा") || previewText.includes("गाउँमा"),
      `expected 26s stitched live preview to also include trailing speech, got: "${previewText}"`
    );

    await rpc({ type: "stop-stream", mode: "greedy", finalize: false });
  } finally {
    globalThis.caches = origCaches;
    await srv.close();
  }
});
