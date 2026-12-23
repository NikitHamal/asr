import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "../vendor/ort.wasm.min.mjs";
import { logMel } from "../js/features.js";
import { greedy } from "../js/ctc.js";
import {
  createShrotaConformerSession,
  createShrotaAedSession,
  resetShrotaWasm,
} from "../js/gguf_session.js";
import { handleWorkerMessage, clearTiers, resetWasmPrefetch } from "../js/asr-worker.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

function readWavF32(filePath) {
  const buf = fs.readFileSync(filePath);
  // Minimal PCM16 mono 16kHz WAV reader (scan for 'data' chunk)
  let off = 12;
  while (off + 8 <= buf.length) {
    const id = buf.toString("ascii", off, off + 4);
    const sz = buf.readUInt32LE(off + 4);
    off += 8;
    if (id === "data") {
      const n = Math.floor(sz / 2);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = buf.readInt16LE(off + i * 2) / 32768.0;
      return out;
    }
    off += sz + (sz & 1);
  }
  throw new Error(`No data chunk in ${filePath}`);
}

function jsonResp(obj, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers({ "content-type": "application/json" }),
    async json() { return obj; },
  };
}

function bytesResp(u8, status = 200) {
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

function makeSelfHarness() {
  const messages = [];
  globalThis.self = {
    postMessage(msg) { messages.push(msg); },
  };
  return messages;
}

async function rpc(messages, payload, ports = []) {
  const id = payload.id;
  await handleWorkerMessage({ data: payload, ports });
  const resp = messages.find((m) => m.type === "response" && m.id === id);
  assert.ok(resp, `Missing worker response for id=${id}`);
  return resp;
}

function createLocalFetcher(overrideFn = null) {
  const fetched = [];
  const fn = async (url) => {
    const s = String(url);
    fetched.push(s);
    if (overrideFn) {
      const r = await overrideFn(s);
      if (r !== undefined) return r;
    }
    const u = new URL(s);
    const localPath = path.join(ROOT, u.pathname.replace(/^\/+/, ""));
    if (!fs.existsSync(localPath) || fs.statSync(localPath).isDirectory()) {
      return { ok: false, status: 404, headers: new Headers() };
    }
    if (localPath.endsWith(".json")) {
      return jsonResp(JSON.parse(fs.readFileSync(localPath, "utf8")));
    }
    const buf = fs.readFileSync(localPath);
    return bytesResp(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
  };
  return { fetch: fn, fetched };
}

async function testAllModelsDirect() {
  resetShrotaWasm();
  const wave = readWavF32(path.join(ROOT, "samples/test_slr54_03.wav"));
  const expected = "धर्मशाला पनि बनाउन";

  const metaOf = name => JSON.parse(fs.readFileSync(path.join(ROOT, name, "meta.json"), "utf8"));
  const names = fs.readdirSync(ROOT).filter(d => d.startsWith("model") && fs.existsSync(path.join(ROOT, d, "meta.json")) && metaOf(d).gguf_file);
  assert.ok(names.length > 0, "no model has a GGUF");
  for (const name of names) {
    const mdir = path.join(ROOT, name);
    const meta = metaOf(name);
    const ggufBytes = fs.readFileSync(path.join(mdir, meta.gguf_file));
    const cmvn = JSON.parse(fs.readFileSync(path.join(mdir, "cmvn.json"), "utf8"));
    const tok = JSON.parse(fs.readFileSync(path.join(mdir, "tokenizer.json"), "utf8"));
    const { data, frames } = logMel(wave, cmvn);

    const sess = await createShrotaConformerSession(ggufBytes);
    assert.equal(sess.backend, "gguf-wasm");
    const V = tok.pieces.length;
    assert.equal(sess.vocabSize, V);
    assert.equal(sess.dModel, meta.stream_cfg.d_model);
    assert.equal(sess.nMels, 80);

    const off = sess.runOffline(data, frames);
    assert.ok(off.T > 0);
    const text = greedy(off.lp, off.T, tok.pieces.length, tok.pieces, { postprocess: true });
    assert.equal(text, expected, `${name}: expected "${expected}", got "${text}"`);

    // Streaming check
    sess.streamReset();
    const usable = frames - (frames % 4);
    const allLp = [];
    for (let p = 0; p < usable; p += 32) {
      const len = Math.min(32, usable - p);
      const step = sess.streamStep(data.subarray(p * 80, (p + len) * 80), len);
      assert.equal(step.T, len / 4);
      allLp.push(step.lp);
    }
    assert.ok(allLp.length > 0);

    if (meta.aed_gguf) {
      assert.ok(off.encHidden, `${name} must expose enc_hidden`);
      const aedBytes = fs.readFileSync(path.join(mdir, meta.aed_gguf));
      const aed = await createShrotaAedSession(aedBytes);
      const ysIn = Int32Array.from([V, 10, 20, V + 2, V, 10, V + 2, V + 2]);
      const ysMask = Float32Array.from([1, 1, 1, 0, 1, 1, 0, 0]);
      const scores = aed.scoreAed(off.encHidden.data, off.encHidden.dims[1], ysIn, ysMask, 2, 4);
      assert.equal(scores.length, 2);
      assert.ok(Number.isFinite(scores[0]) && Number.isFinite(scores[1]));
      aed.dispose();
    }

    sess.dispose();
    assert.throws(() => sess.streamReset(), /disposed/i);
  }
  console.log("PASS: direct GGUF load, offline Devanagari parity, streaming, AED scoring, and dispose for " + names.join(", "));
}

async function testMalformedGgufRejected() {
  await assert.rejects(
    () => createShrotaConformerSession(new Uint8Array([1, 2, 3, 4])),
    /Invalid GGUF/i
  );
  const bad = new Uint8Array(64);
  const dv = new DataView(bad.buffer);
  dv.setUint32(0, 0x46554747, true);
  dv.setUint32(4, 3, true);
  dv.setUint32(8, 999999, true); // excessive tensor count
  await assert.rejects(() => createShrotaConformerSession(bad), /init failed/i);
  console.log("PASS: malformed GGUF buffers rejected safely");
}

async function testWorkerGgufFirstZeroOrtAndStreaming() {
  clearTiers();
  resetWasmPrefetch();
  const origFetch = globalThis.fetch;
  const { fetch, fetched } = createLocalFetcher();
  globalThis.fetch = fetch;

  try {
    const messages = makeSelfHarness();
    const tierKey = "http://localhost/model_swara/";
    const loadRes = await rpc(messages, {
      id: 1,
      type: "load",
      tierKey,
      baseUrl: tierKey,
      pageBase: "http://localhost/",
      loadLm: true,
      preferGguf: true,
    });
    assert.equal(loadRes.ok, true, `load failed: ${loadRes.error}`);
    assert.equal(loadRes.data.backend, "gguf-wasm");
    assert.equal(loadRes.data.hasStreaming, true);
    assert.equal(loadRes.data.lmReady, true);

    // Zero ORT CDN or ONNX model fetches!
    assert.equal(fetched.some((u) => u.includes("ort-wasm")), false, "Must NOT fetch ORT WASM when GGUF succeeds");
    assert.equal(fetched.some((u) => u.endsWith(".onnx")), false, "Must NOT fetch any ONNX files when GGUF succeeds");
    assert.ok(fetched.some((u) => u.endsWith("model.q8_0.gguf")), "Must fetch unified model.q8_0.gguf");

    // Offline beam+LM+AED rescorer transcription on real Nepali WAV
    const wave = readWavF32(path.join(ROOT, "samples/test_slr54_03.wav"));
    const txRes = await rpc(messages, {
      id: 2,
      type: "transcribe",
      tierKey,
      wave,
      opts: { mode: "beam" },
    });
    assert.equal(txRes.ok, true, `transcribe failed: ${txRes.error}`);
    assert.equal(txRes.data.mode, "beam+LM+rescorer");
    assert.equal(txRes.data.devanagari, "धर्मशाला पनि बनाउन");
    assert.ok(fetched.some((u) => u.endsWith("aed.q8_0.gguf")), "Must lazy-load aed.q8_0.gguf");
    assert.equal(fetched.some((u) => u.endsWith("aed_rescorer.int8.onnx")), false, "Must NOT fetch aed_rescorer.int8.onnx");

    // Stateful 320 ms streaming via worker
    const stRes = await rpc(messages, { id: 3, type: "start-stream", tierKey, useStreaming: true, livePreview: true });
    assert.equal(stRes.ok, true);
    assert.equal(stRes.data.streamingMode, "stateful");
    assert.equal(fetched.some((u) => u.includes("model.stream.int8.onnx")), false, "Must NOT fetch duplicate stream ONNX");

    const step = 5120; // 320 ms @ 16 kHz
    for (let p = 0; p < wave.length; p += step) {
      const chunk = wave.subarray(p, Math.min(p + step, wave.length));
      await handleWorkerMessage({ data: { type: "audio-chunk", pcm: chunk, finalChunk: p + step >= wave.length } });
    }
    const stopRes = await rpc(messages, { id: 4, type: "stop-stream", mode: "greedy", finalize: false });
    assert.equal(stopRes.ok, true, `stop-stream failed: ${stopRes.error}`);
    assert.equal(stopRes.data.stats.streamingMode, "stateful");
    assert.ok(stopRes.data.stats.chunks > 0);
    const partials = messages.filter((m) => m.type === "partial");
    assert.ok(partials.length > 0, "Expected live streaming partials");
    assert.ok(stopRes.data.result.devanagari.length > 0, "Expected non-empty streamed Devanagari");

    // Dispose and reload cleanly
    const dispRes = await rpc(messages, { id: 5, type: "dispose", tierKey });
    assert.equal(dispRes.ok, true);
    const reloadRes = await rpc(messages, {
      id: 6,
      type: "load",
      tierKey,
      baseUrl: tierKey,
      pageBase: "http://localhost/",
      preferGguf: true,
    });
    assert.equal(reloadRes.ok, true);
    assert.equal(reloadRes.data.backend, "gguf-wasm");
    await rpc(messages, { id: 7, type: "dispose", tierKey });
    console.log("PASS: worker GGUF-first (zero ORT/ONNX fetches), beam+LM+AED rescorer, stateful streaming, and dispose/reload");
  } finally {
    globalThis.fetch = origFetch;
  }
}

async function testGguf404FallsBackToOnnx() {
  clearTiers();
  resetWasmPrefetch();
  const origFetch = globalThis.fetch;
  const origCreate = ort.InferenceSession.create;
  const origWarn = console.warn;
  const warnings = [];
  const { fetch, fetched } = createLocalFetcher((s) => {
    if (s.endsWith("model.q8_0.gguf")) return { ok: false, status: 404, headers: new Headers() };
    if (s.endsWith("ort-wasm-simd-threaded.wasm")) return { ok: false, status: 500, headers: new Headers() };
    return undefined;
  });
  globalThis.fetch = fetch;
  console.warn = (...args) => warnings.push(args.join(" "));
  ort.InferenceSession.create = async () => ({
    run: async () => ({ logp: { data: new Float32Array(512), dims: [1, 1, 512] } }),
    release: async () => {},
  });

  try {
    const messages = makeSelfHarness();
    const res = await rpc(messages, {
      id: 99,
      type: "load",
      tierKey: "http://localhost/model_tiny_v8/",
      baseUrl: "http://localhost/model_tiny_v8/",
      pageBase: "http://localhost/",
      preferGguf: true,
    });
    assert.equal(res.ok, true, `fallback failed: ${res.error}`);
    assert.equal(res.data.backend, "onnx-wasm");
    assert.ok(fetched.some((u) => u.endsWith("model.q8_0.gguf")));
    assert.ok(fetched.some((u) => u.endsWith("model.int8.onnx")));
    assert.ok(warnings.some((w) => w.includes("falling back to ONNX")));
    await rpc(messages, { id: 100, type: "dispose", tierKey: "http://localhost/model_tiny_v8/" });
    console.log("PASS: automatic ONNX fallback on GGUF 404");
  } finally {
    globalThis.fetch = origFetch;
    ort.InferenceSession.create = origCreate;
    console.warn = origWarn;
  }
}

async function main() {
  await testAllModelsDirect();
  await testMalformedGgufRejected();
  await testWorkerGgufFirstZeroOrtAndStreaming();
  await testGguf404FallsBackToOnnx();
}

main();
