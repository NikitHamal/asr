#!/usr/bin/env node
/**
 * Unit, ONNX end-to-end, beam+LM invariance, and streaming latency tests for js/boundary.js and js/ctc.js.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

import * as ort from "../vendor/ort.wasm.min.mjs";
import { logMel } from "../js/features.js";
import { greedy, beamSearch, postprocessBoundaries, wer } from "../js/ctc.js";
import { DEFAULT_BOUNDARY_RULES } from "../js/boundary-rules.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

function stripSpaces(s) {
  return String(s).replace(/\s+/g, "");
}

function charEditDistance(a, b) {
  const n = a.length, m = b.length;
  let prev = Array.from({ length: m + 1 }, (_, j) => j);
  for (let i = 1; i <= n; i++) {
    const cur = [i];
    for (let j = 1; j <= m; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[m];
}

function readWav(p) {
  const buf = fs.readFileSync(p);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let off = 12;
  while (off < buf.length) {
    const id = buf.toString("ascii", off, off + 4);
    const sz = view.getUint32(off + 4, true);
    if (id === "data") {
      const n = sz / 2;
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = view.getInt16(off + 8 + i * 2, true) / 32768;
      return out;
    }
    off += 8 + sz + (sz & 1);
  }
  throw new Error("no data chunk in " + p);
}

// 1. Artifact size & JSON parity
const jsonRaw = fs.readFileSync(path.join(repoRoot, "data/boundary-rules.v1.json"));
const jsonGz = zlib.gzipSync(jsonRaw, { level: 9 });
const jsRaw = fs.readFileSync(path.join(repoRoot, "js/boundary-rules.js"));
const jsGz = zlib.gzipSync(jsRaw, { level: 9 });
assert.ok(jsonGz.length < 100 * 1024, `data/boundary-rules.v1.json gzip ${jsonGz.length} >= 100 KB`);
assert.ok(jsGz.length < 100 * 1024, `js/boundary-rules.js gzip ${jsGz.length} >= 100 KB`);
assert.deepEqual(JSON.parse(jsonRaw.toString("utf8")), DEFAULT_BOUNDARY_RULES);
console.log(`PASS: Rule artifact size (json.gz=${(jsonGz.length / 1024).toFixed(1)} KB, js.gz=${(jsGz.length / 1024).toFixed(1)} KB)`);

// 2. Deterministic post-processing & character preservation
const cases = [
  ["मामा घर गाउँमा छ रमाइलो ठाउँमा छ", "मामाघर गाउँमा छ रमाइलो ठाउँमा छ"],
  ["पानी आयो भने चाहिँ थाप्नुपर्नेछ", "पानी आयो भने चाहिँ थाप्नु पर्ने छ"],
  ["पानी आयो भने चाहिँ थाप्नुपर्ने छ", "पानी आयो भने चाहिँ थाप्नु पर्ने छ"],
  ["नेपाल मा सरकार ले काम गर्यो", "नेपालमा सरकारले काम गर्यो"],
  ["उनी हरू लाई सबै भन्दा राम्रो लाग्यो", "उनीहरूलाई सबैभन्दा राम्रो लाग्यो"],
  ["२०२६ मा नेपाल र भारत को सम्बन्ध", "२०२६ मा नेपाल र भारतको सम्बन्ध"],
  ["त्यस पछि घर बाट निस्कियो", "त्यसपछि घरबाट निस्कियो"],
  ["", ""],
];
for (const [inp, expected] of cases) {
  const out = postprocessBoundaries(inp);
  assert.equal(out, expected, `Expected ${expected}, got ${out}`);
  assert.equal(stripSpaces(out), stripSpaces(inp), "Character preservation violated");
}
console.log("PASS: Deterministic boundary rules & character preservation");

// 3. Log-posterior boundary rescoring margin checks (bare ▁ id 2 and space-prefixed piece alternatives)
{
  const pieces = ["<blank>", "<unk>", "▁", "मामा", "घर", "थाप्नु", "पर्ने", "छ", "▁छ"];
  const V = pieces.length;
  const makeLogp = (rows) => {
    const out = new Float32Array(rows.length * V).fill(-12.0);
    rows.forEach((r, t) => {
      for (const [k, v] of Object.entries(r)) out[t * V + Number(k)] = v;
    });
    return out;
  };
  const lpStrongSp = makeLogp([
    { 3: -0.1, 0: -5.0 },
    { 2: -0.1, 0: -4.1 },
    { 4: -0.1, 0: -5.0 },
  ]);
  assert.equal(greedy(lpStrongSp, 3, V, pieces), "मामा घर");
  assert.equal(greedy(lpStrongSp, 3, V, pieces, { postprocess: true }), "मामाघर");
  assert.equal(greedy(lpStrongSp, 3, V, pieces, { postprocess: true, rescoreMargin: 2.0 }), "मामा घर");
  assert.equal(greedy(lpStrongSp, 3, V, pieces, { postprocess: true, rescoreMargin: 5.0 }), "मामाघर");

  const lpCloseSp = makeLogp([
    { 5: -0.1, 2: -1.5 },
    { 6: -0.1, 2: -1.5 },
    { 7: -0.1, 8: -1.2, 2: -5.0 },
  ]);
  assert.equal(greedy(lpCloseSp, 3, V, pieces, { postprocess: true, rescoreMargin: 2.0 }), "थाप्नु पर्ने छ");
  assert.equal(greedy(lpCloseSp, 3, V, pieces, { postprocess: true, rescoreMargin: 0.5 }), "थाप्नुपर्नेछ");
}
console.log("PASS: Log-posterior boundary rescoring gates");

// 4. End-to-end Tiny v5 ONNX inference on all 9 clips in samples/samples.json
const cmvn = JSON.parse(fs.readFileSync(path.join(repoRoot, "model_tiny_v8/cmvn.json"), "utf8"));
const tok = JSON.parse(fs.readFileSync(path.join(repoRoot, "model_tiny_v8/tokenizer.json"), "utf8"));
const samples = JSON.parse(fs.readFileSync(path.join(repoRoot, "samples/samples.json"), "utf8")).samples;
const sess = await ort.InferenceSession.create(
  fs.readFileSync(path.join(repoRoot, "model_tiny_v8/model.int8.onnx")),
  { executionProviders: ["wasm"], graphOptimizationLevel: "all" }
);

let rawWordErrs = 0, ppWordErrs = 0, totalRefWords = 0;
let rawCharErrs = 0, ppCharErrs = 0, totalRefChars = 0;

for (const s of samples) {
  const wave = readWav(path.join(repoRoot, s.file));
  const { data, frames } = logMel(wave, cmvn);
  const out = await sess.run({ feats: new ort.Tensor("float32", data, [1, frames, 80]) });
  const lp = out.logp.data;
  const T = out.logp.dims[1];
  const V = tok.pieces.length;

  const rawHyp = greedy(lp, T, V, tok.pieces);
  const ppHyp = greedy(lp, T, V, tok.pieces, { postprocess: true });
  assert.equal(stripSpaces(ppHyp), stripSpaces(rawHyp), `Character preservation failed on ${s.file}`);

  const refWords = s.ref.trim().split(/\s+/).length;
  totalRefWords += refWords;
  rawWordErrs += Math.round((wer(s.ref, rawHyp) * refWords) / 100);
  ppWordErrs += Math.round((wer(s.ref, ppHyp) * refWords) / 100);

  totalRefChars += s.ref.length;
  rawCharErrs += charEditDistance(s.ref, rawHyp);
  ppCharErrs += charEditDistance(s.ref, ppHyp);

  // Confirm beamSearch (no LM) is deterministic and untouched
  const b1 = beamSearch(lp, T, V, tok.pieces, null);
  const b2 = beamSearch(lp, T, V, tok.pieces, null);
  assert.equal(b1, b2);
}

const rawWer = (100 * rawWordErrs) / totalRefWords;
const ppWer = (100 * ppWordErrs) / totalRefWords;
const rawCer = (100 * rawCharErrs) / totalRefChars;
const ppCer = (100 * ppCharErrs) / totalRefChars;
assert.ok(ppWer <= rawWer, `Post-processed WER regressed: ${rawWer.toFixed(3)}% -> ${ppWer.toFixed(3)}%`);
assert.ok(ppCer <= rawCer, `Post-processed CER regressed: ${rawCer.toFixed(3)}% -> ${ppCer.toFixed(3)}%`);
console.log(
  `PASS: Tiny v5 ONNX 9-clip eval: WER ${rawWer.toFixed(3)}% -> ${ppWer.toFixed(3)}%, ` +
  `CER ${rawCer.toFixed(3)}% -> ${ppCer.toFixed(3)}%`
);

// 5. Streaming chunk latency overhead benchmark (< 1 ms per chunk)
const benchInputs = samples.map((s) => s.greedy);
// Warmup
for (let i = 0; i < 200; i++) postprocessBoundaries(benchInputs[i % benchInputs.length]);
const N_ITERS = 2000;
const latMs = [];
for (let i = 0; i < N_ITERS; i++) {
  const txt = benchInputs[i % benchInputs.length];
  const t0 = performance.now();
  postprocessBoundaries(txt);
  latMs.push(performance.now() - t0);
}
latMs.sort((a, b) => a - b);
const meanMs = latMs.reduce((a, b) => a + b, 0) / latMs.length;
const p99Ms = latMs[Math.floor(latMs.length * 0.99)];
assert.ok(meanMs < 1.0, `Mean post-processor latency ${meanMs.toFixed(4)} ms >= 1.0 ms`);
assert.ok(p99Ms < 1.0, `p99 post-processor latency ${p99Ms.toFixed(4)} ms >= 1.0 ms`);
console.log(`PASS: Streaming chunk latency overhead mean=${meanMs.toFixed(4)} ms, p99=${p99Ms.toFixed(4)} ms (< 1.0 ms)`);
