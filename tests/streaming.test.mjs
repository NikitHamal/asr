import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import test from "node:test";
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

test("lazy-loads stream_onnx on first startStream, emits stateful partials, and skips offline finalize in greedy mode", async () => {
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
    assert.equal(stopGreedy.data.result.mode, "streaming-greedy");
    assert.ok(stopGreedy.data.result.devanagari.length > 0, "expected non-empty Devanagari transcript");

    // 5. Second live recording reuses cached streamSession without re-fetching, and beam mode runs offline finalization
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
