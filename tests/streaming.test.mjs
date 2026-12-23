import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import test from "node:test";
import { enhanceWave } from "../js/audio-enhance.js";
import * as ort from "../vendor/ort.wasm.min.mjs";
import { fileURLToPath } from "node:url";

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

function startFixtureServer(rootDir, { failPaths = new Set() } = {}) {
  const requests = [];
  const server = http.createServer((req, res) => {
    const urlPath = (req.url || "/").split("?")[0];
    requests.push({ method: req.method, path: urlPath });
    if (failPaths.has(urlPath)) {
      res.writeHead(404);
      res.end("Not Found");
      return;
    }
    const full = path.join(rootDir, urlPath);
    if (!full.startsWith(rootDir) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.writeHead(404);
      res.end("Not Found");
      return;
    }
    const stat = fs.statSync(full);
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

// Install a minimal worker global `self` before importing asr-worker.js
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
  if (!resp.ok) throw new Error(resp.error);
  return { data: resp.data, events };
}

test("lazy-loads stream_onnx, emits stateful captions and refines Greedy offline on stop", async () => {
  clearTiers();
  const srv = await startFixtureServer(ROOT);
  try {
    const baseUrl = `${srv.origin}model_tiny_v8/`;
    const tierKey = "tiny_v8_lazy";

    // 1. Initial load must NOT fetch model.stream.int8.onnx
    const loadRes = await rpc({ type: "load", tierKey, baseUrl, pageBase: srv.origin });
    assert.equal(loadRes.data.hasStreaming, true);
    assert.equal(
      srv.requests.some((r) => r.path.includes("model.stream.int8.onnx")),
      false,
      "initial load must defer model.stream.int8.onnx download"
    );

    // 2. startStream with useStreaming: false must NOT fetch model.stream.int8.onnx
    const swRes = await rpc({ type: "start-stream", tierKey, useStreaming: false });
    assert.equal(swRes.data.streamingMode, "sliding-window");
    assert.equal(
      srv.requests.some((r) => r.path.includes("model.stream.int8.onnx")),
      false,
      "useStreaming=false must not fetch model.stream.int8.onnx"
    );
    await rpc({ type: "stop-stream", mode: "greedy", finalize: false });

    // 3. First live recording with useStreaming: true lazy-loads model.stream.int8.onnx with status updates
    const start1 = await rpc({ type: "start-stream", tierKey, useStreaming: true });
    assert.equal(start1.data.streamingMode, "stateful");
    assert.equal(
      srv.requests.filter((r) => r.path === "/model_tiny_v8/model.stream.int8.onnx").length,
      1,
      "first startStream should fetch model.stream.int8.onnx once"
    );
    const statuses = start1.events.filter((e) => e.type === "status").map((e) => e.text);
    assert.ok(
      statuses.some((s) => s.includes("Downloading streaming model") || s.includes("Starting streaming model")),
      `expected streaming download/start status, got: ${JSON.stringify(statuses)}`
    );

    // 4. Push 320 ms chunks from a real Nepali sample and verify stateful partials
    const wav = readWav16k(path.join(ROOT, "samples/test_fleurs_00.wav"));
    const slice = wav.subarray(0, 16000 * 3); // 3 seconds
    const partialStart = posted.length;
    for (let i = 0; i < slice.length; i += 5120) {
      const seg = slice.subarray(i, Math.min(slice.length, i + 5120));
      const isFinal = i + 5120 >= slice.length;
      const before = posted.length;
      await handleWorkerMessage({ data: { type: "audio-chunk", pcm: seg, finalChunk: isFinal } });
      // Wait for drainQueue to emit the partial for this chunk before sending the next (as in 320 ms live capture)
      if (!isFinal) {
        const deadline = Date.now() + 5000;
        while (!posted.slice(before).some((m) => m.type === "partial") && Date.now() < deadline) {
          await new Promise((r) => setTimeout(r, 10));
        }
      }
    }
    const stopGreedy = await rpc({ type: "stop-stream", mode: "greedy", finalize: true });
    const partials = posted.slice(partialStart).filter((m) => m.type === "partial");
    assert.ok(partials.length > 0, "expected stateful partial emissions");
    assert.ok(partials.every((p) => p.streamingMode === "stateful"));
    assert.equal(stopGreedy.data.stats.streamingMode, "stateful");
    const offline = await rpc({ type: "transcribe", tierKey, wave: slice, opts: { mode: "greedy" } });
    assert.equal(stopGreedy.data.result.mode, "greedy");
    assert.equal(stopGreedy.data.result.devanagari, offline.data.devanagari);
    assert.deepEqual(stopGreedy.data.result.romanized, offline.data.romanized);
    assert.equal(srv.requests.some(r => r.path.includes("lm.")), false);
    assert.ok(stopGreedy.data.result.devanagari.length > 0, "expected non-empty Devanagari transcript");

    // Check packet invariance without letting the offline pass mask dropped frames.
    let streamingText;
    for (const size of [5120, 320, 997]) {
      await rpc({ type: "start-stream", tierKey });
      for (let i = 0; i < slice.length; i += size) {
        await handleWorkerMessage({ data: { type: "audio-chunk", pcm: slice.subarray(i, i + size) } });
      }
      if (size === 320) {
        await handleWorkerMessage({ data: { type: "audio-chunk", pcm: new Float32Array(), finalChunk: true } });
      }
      const { data } = await rpc({ type: "stop-stream", mode: "greedy", finalize: false });
      assert.deepEqual(data.pcm, slice);
      assert.equal(data.stats.chunks, stopGreedy.data.stats.chunks);
      assert.equal(data.result.mode, "streaming-greedy");
      streamingText ??= data.result.devanagari;
      assert.ok(streamingText.length > 0);
      assert.equal(data.result.devanagari, streamingText);
    }

    // Beam also reuses the streaming session and finalizes offline.
    const start2 = await rpc({ type: "start-stream", tierKey, useStreaming: true });
    assert.equal(start2.data.streamingMode, "stateful");
    assert.equal(
      srv.requests.filter((r) => r.path === "/model_tiny_v8/model.stream.int8.onnx").length,
      1,
      "second startStream must reuse cached streamSession"
    );
    await handleWorkerMessage({ data: { type: "audio-chunk", pcm: slice, finalChunk: true } });
    const stopBeam = await rpc({ type: "stop-stream", mode: "beam", finalize: true });
    assert.equal(stopBeam.data.result.mode, "beam+LM");
    assert.ok(stopBeam.data.result.devanagari.length > 0);
  } finally {
    await srv.close();
  }
});

test("whisperBoost lifts a quiet recording for captions and the final transcript", async (t) => {
  clearTiers();
  const srv = await startFixtureServer(ROOT);
  t.after(() => srv.close());
  const tierKey = "boost";
  await rpc({ type: "load", tierKey, baseUrl: `${srv.origin}model_tiny_v8/`, pageBase: srv.origin });
  const quiet = readWav16k(path.join(ROOT, "samples/test_fleurs_00.wav")).subarray(0, 48000).map((x) => x * 0.02);
  const heard = quiet.slice();
  const boosted = enhanceWave(quiet).pcm;
  assert.notDeepEqual(boosted, quiet);
  const expected = (await rpc({ type: "transcribe", tierKey, wave: boosted.slice(), opts: { mode: "greedy" } })).data;

  for (const livePreview of [true, false]) {
    await rpc({ type: "start-stream", tierKey, livePreview, whisperBoost: true });
    for (let i = 0; i < quiet.length; i += 5120) {
      await handleWorkerMessage({ data: { type: "audio-chunk", pcm: quiet.subarray(i, i + 5120) } });
    }
    const { data } = await rpc({ type: "stop-stream", mode: "greedy", finalize: true });
    assert.equal(data.result.devanagari, expected.devanagari);
    assert.deepEqual(data.pcm, boosted);
    assert.deepEqual(quiet, heard, "captured audio must not be modified");
  }

  const off = await rpc({ type: "start-stream", tierKey, whisperBoost: false });
  assert.equal(off.data.streamingMode, "stateful");
  await handleWorkerMessage({ data: { type: "audio-chunk", pcm: quiet, finalChunk: true } });
  assert.deepEqual((await rpc({ type: "stop-stream", mode: "greedy", finalize: true })).data.pcm, quiet);
});

test("falls back gracefully to sliding-window mode when stream_onnx fails to fetch", async () => {
  clearTiers();
  const srv = await startFixtureServer(ROOT, {
    failPaths: new Set(["/model_tiny_v8/model.stream.int8.onnx"]),
  });
  const warnings = [];
  const origWarn = console.warn;
  console.warn = (...args) => warnings.push(args.map(String).join(" "));
  try {
    const baseUrl = `${srv.origin}model_tiny_v8/`;
    const tierKey = "tiny_v8_fail";
    await rpc({ type: "load", tierKey, baseUrl, pageBase: srv.origin });

    const startRes = await rpc({ type: "start-stream", tierKey, useStreaming: true });
    assert.equal(startRes.data.streamingMode, "sliding-window");
    assert.ok(
      warnings.some((w) => w.includes("Streaming ONNX load failed")),
      `expected fallback warning, got: ${JSON.stringify(warnings)}`
    );

    const stopRes = await rpc({ type: "stop-stream", mode: "greedy", finalize: false });
    assert.equal(stopRes.data.stats.streamingMode, "sliding-window");
  } finally {
    console.warn = origWarn;
    await srv.close();
  }
});

test("failed live inference recovers offline, accepts another stream and releases sessions", async (t) => {
  const srv = await startFixtureServer(ROOT);
  t.after(() => srv.close());
  const tierKey = "recovery";
  const baseUrl = srv.origin + "model_tiny_v8/";
  const proto = ort.InferenceSession.prototype;
  const run = proto.run;
  let calls = 0;
  t.mock.method(proto, "run", function (feeds) {
    if (feeds.cache_k && ++calls === 3) return Promise.reject(new Error("interrupted"));
    return run.call(this, feeds);
  });
  const release = t.mock.method(proto, "release");
  await rpc({ type: "load", tierKey, baseUrl, pageBase: srv.origin });
  const wave = readWav16k(path.join(ROOT, "samples/test_fleurs_00.wav")).slice(0, 48000);
  const expected = await rpc({ type: "transcribe", tierKey, wave, opts: { mode: "greedy" } });
  await rpc({ type: "start-stream", tierKey });
  await assert.rejects(rpc({ type: "start-stream", tierKey }), /already active/);
  for (let i = 0; i < wave.length; i += 5120) {
    await handleWorkerMessage({ data: { type: "audio-chunk", pcm: wave.subarray(i, i + 5120) } });
  }
  const { data } = await rpc({ type: "stop-stream", mode: "greedy" });
  assert.equal(data.stats.inferenceError, "interrupted");
  assert.equal(data.result.mode, "greedy");
  assert.equal(data.result.devanagari, expected.data.devanagari);
  assert.deepEqual(data.pcm, wave);
  await rpc({ type: "start-stream", tierKey });
  await handleWorkerMessage({ data: { type: "audio-chunk", pcm: wave, finalChunk: true } });
  const retry = await rpc({ type: "stop-stream", mode: "greedy" });
  assert.equal(retry.data.stats.inferenceError, null);
  assert.equal(retry.data.result.mode, "greedy");
  assert.equal(retry.data.result.devanagari, expected.data.devanagari);
  await rpc({ type: "dispose", tierKey });
  assert.equal(release.mock.callCount(), 2);
  await assert.rejects(rpc({ type: "start-stream", tierKey }), /not loaded/);
});

test("record-only reuses completed offline segments and retries a failed segment on Stop", async (t) => {
  const srv = await startFixtureServer(ROOT);
  t.after(() => srv.close());
  const tierKey = "record-ahead";
  await rpc({ type: "load", tierKey, baseUrl: srv.origin + "model_tiny_v8/", pageBase: srv.origin });
  const clip = readWav16k(path.join(ROOT, "samples/test_fleurs_00.wav"));
  const wave = new Float32Array(48 * 16000);
  for (let i = 0; i < wave.length; i += clip.length + 4000) {
    wave.set(clip.subarray(0, wave.length - i), i);
  }
  const calls = t.mock.method(ort.InferenceSession.prototype, "run");
  const expected = await rpc({ type: "transcribe", tierKey, wave, opts: { mode: "greedy" } });
  const offlineRuns = calls.mock.callCount();
  calls.mock.resetCalls();
  const start = posted.length;
  await rpc({ type: "start-stream", tierKey, livePreview: false });
  const push = (pcm) => handleWorkerMessage({ data: { type: "audio-chunk", pcm } });
  await push(wave.subarray(0, 22 * 16000));
  assert.equal(calls.mock.callCount(), 0, "the split is still undecided at exactly 22 seconds");
  await push(wave.subarray(22 * 16000, 23 * 16000));
  assert.equal(calls.mock.callCount(), 1);
  await calls.mock.calls[0].result;
  await new Promise(resolve => setImmediate(resolve));
  calls.mock.mockImplementationOnce(async () => { throw new Error("interrupted"); });
  await push(wave.subarray(23 * 16000));
  assert.equal(calls.mock.callCount(), 2);
  const { data } = await rpc({ type: "stop-stream", mode: "greedy" });
  assert.equal(calls.mock.callCount(), offlineRuns + 1, "only the failed segment should run twice");
  assert.ok(!posted.slice(start).some(m => m.type === "partial"));
  assert.deepEqual(data.pcm, wave);
  assert.equal(data.result.devanagari, expected.data.devanagari);
  assert.deepEqual(data.result.romanized, expected.data.romanized);
  await rpc({ type: "dispose", tierKey });
});

test("stop includes a late tail, reports a missing tail and allows another recording", async (t) => {
  const srv = await startFixtureServer(ROOT);
  t.after(() => srv.close());
  const tierKey = "flush";
  await rpc({ type: "load", tierKey, baseUrl: srv.origin + "model_tiny_v8/", pageBase: srv.origin });
  const port = { close() {} };
  const start = () => rpc({ type: "start-stream", tierKey, livePreview: false }, [port]);
  await start();
  const stop = rpc({ type: "stop-stream", finalize: false });
  await new Promise((resolve) => setTimeout(resolve, 300));
  port.onmessage({ data: { type: "audio-chunk", pcm: Float32Array.of(0.5), finalChunk: true } });
  assert.deepEqual((await stop).data.pcm, Float32Array.of(0.5));
  await start();
  await assert.rejects(rpc({ type: "stop-stream", waitFlushMs: 5 }), /Recording incomplete/);
  await start();
  port.onmessage({ data: { type: "audio-chunk", pcm: new Float32Array(), finalChunk: true } });
  await rpc({ type: "stop-stream" });
  await rpc({ type: "dispose", tierKey });
});
