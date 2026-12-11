import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";
import { NgramLM, parseBinaryLM, loadLM, clearLMCache } from "../js/lm.js";
import { beamSearch } from "../js/ctc.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const UNK_PEN = 0.01;
const OOV_FLOOR_OFFSET = 1.0;

function refFindCount(ws, ks, s, e, w) {
  let lo = s, hi = e - 1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1, v = ws[m];
    if (v === w) return ks[m];
    if (v < w) lo = m + 1; else hi = m - 1;
  }
  return 0;
}

// Reference implementation matching the previous Map-based NgramLM (with bounded OOV floor).
class LegacyMapNgramLM {
  constructor(d) {
    this.d = d; this.order = d.order; this.D = d.D; this.V = d.V; this.N = d.N;
    this.id = new Map(d.words.map((w, i) => [w, i]));
    let minCnt = Infinity;
    for (let i = 0; i < d.words.length; i++) {
      const c = d.uni[i];
      if (d.words[i] !== "<s>" && c > 0 && c < minCnt) minCnt = c;
    }
    if (!Number.isFinite(minCnt)) minCnt = 1;
    const denom = this.N + UNK_PEN * (this.V + 1);
    this.oovFloor = (denom > 0 ? Math.log((minCnt + UNK_PEN) / denom) : -20.0) - OOV_FLOOR_OFFSET;
    this.Vk = d.words.length;
    this.bi = new Map(d.bc.map((c, j) => [c, j]));
    this.tri = new Map(d.tc.map((c, j) => [c, j]));
    this.cache = new Map();
  }

  logprob(hist, w) {
    const key = hist.join("\u0001") + "\u0002" + w;
    const hit = this.cache.get(key);
    if (hit !== undefined) return hit;
    const d = this.d;
    const h = this.order > 1 ? Array(this.order - 1).fill("<s>").concat(hist).slice(-(this.order - 1)) : [];
    const wi = this.id.has(w) ? this.id.get(w) : -1;
    const cnt = wi >= 0 ? d.uni[wi] : 0;
    let p = (cnt + UNK_PEN) / (this.N + UNK_PEN * (this.V + 1));
    const hi = h.map((x) => (this.id.has(x) ? this.id.get(x) : -1));
    for (let k = 1; k < this.order; k++) {
      const ctx = hi.slice(hi.length - k);
      if (Math.min(...ctx) < 0) continue;
      let j, tot, nt, s, e, ws, ks;
      if (k === 1) {
        j = this.bi.get(ctx[0]); if (j === undefined) continue;
        tot = d.bt[j]; nt = d.bn[j]; s = d.bo[j]; e = d.bo[j + 1]; ws = d.bw; ks = d.bk;
      } else {
        j = this.tri.get(ctx[0] * this.Vk + ctx[1]); if (j === undefined) continue;
        tot = d.tt[j]; nt = d.tn[j]; s = d.to[j]; e = d.to[j + 1]; ws = d.tw; ks = d.tk;
      }
      if (tot <= 0) continue;
      const c = wi >= 0 ? refFindCount(ws, ks, s, e, wi) : 0;
      p = Math.max(c - this.D, 0) / tot + ((this.D * nt) / tot) * p;
    }
    let r = Math.log(p);
    if (cnt <= 0 && r < this.oovFloor) r = this.oovFloor;
    if (this.cache.size > 400000) this.cache.clear();
    this.cache.set(key, r);
    return r;
  }
}

function loadGzipJson(relPath) {
  const buf = fs.readFileSync(path.join(ROOT, relPath));
  return JSON.parse(zlib.gunzipSync(buf).toString("utf8"));
}

function testEdgeCases() {
  // Empty bc and tc arrays
  const emptyLmData = {
    order: 3, D: 0.75, V: 4, N: 20,
    words: ["</s>", "<s>", "नेपाल", "राम्रो"],
    uni: [5, 0, 10, 5],
    bc: [], bo: [0], bt: [], bn: [], bw: [], bk: [],
    tc: [], to: [0], tt: [], tn: [], tw: [], tk: [],
  };
  const emptyNew = new NgramLM(emptyLmData);
  const emptyOld = new LegacyMapNgramLM(emptyLmData);

  assert.equal(emptyNew.bi, undefined, "this.bi must not be constructed");
  assert.equal(emptyNew.tri, undefined, "this.tri must not be constructed");
  assert.equal("bi" in emptyNew, false, "bi property must not exist on NgramLM");
  assert.equal("tri" in emptyNew, false, "tri property must not exist on NgramLM");

  for (const [hist, w] of [
    [[], "नेपाल"],
    [["नेपाल"], "राम्रो"],
    [["नेपाल", "राम्रो"], "</s>"],
    [["अज्ञात"], "अज्ञात२"],
  ]) {
    assert.equal(emptyNew.logprob(hist, w), emptyOld.logprob(hist, w));
  }

  // Single-element bc and tc + missing keys (below min, in-between, above max)
  const smallData = {
    order: 3, D: 0.75, V: 5, N: 30,
    words: ["</s>", "<s>", "a", "b", "c"],
    uni: [4, 0, 10, 8, 8],
    bc: [2], bo: [0, 2], bt: [10], bn: [2], bw: [3, 4], bk: [6, 4],
    tc: [2 * 5 + 3], to: [0, 1], tt: [6], tn: [1], tw: [4], tk: [5],
  };
  const smallNew = new NgramLM(smallData);
  const smallOld = new LegacyMapNgramLM(smallData);
  for (const h0 of ["<s>", "a", "b", "c", "oov"]) {
    for (const h1 of ["<s>", "a", "b", "c", "oov"]) {
      for (const w of ["</s>", "a", "b", "c", "oov"]) {
        assert.equal(smallNew.logprob([h0, h1], w), smallOld.logprob([h0, h1], w));
      }
    }
  }
  console.log("PASS: edge cases & regression checks (no this.bi / this.tri)");
}

function testFullParity(d) {
  // Verify d.bc and d.tc are strictly ascending
  for (let i = 1; i < d.bc.length; i++) {
    assert.ok(d.bc[i] > d.bc[i - 1], `d.bc not strictly ascending at ${i}`);
  }
  for (let i = 1; i < d.tc.length; i++) {
    assert.ok(d.tc[i] > d.tc[i - 1], `d.tc not strictly ascending at ${i}`);
  }

  const lm = new NgramLM(d);
  const legacy = new LegacyMapNgramLM(d);

  // Regression check on full model
  assert.equal(lm.bi, undefined, "this.bi must not be constructed");
  assert.equal(lm.tri, undefined, "this.tri must not be constructed");
  assert.equal(lm.id.size, legacy.id.size, "this.id size mismatch");

  // Exact logprob() parity across ALL d.bc keys
  let biChecked = 0;
  for (let j = 0; j < d.bc.length; j++) {
    const w0 = d.words[d.bc[j]];
    const targetWord = d.words[d.bw[d.bo[j]]];
    const pNew = lm.logprob([w0], targetWord);
    const pOld = legacy.logprob([w0], targetWord);
    assert.equal(pNew, pOld, `bigram logprob mismatch at bc[${j}] (${w0} -> ${targetWord})`);
    biChecked++;
  }

  // Exact logprob() parity across ALL d.tc keys
  const Vk = d.words.length;
  let triChecked = 0;
  for (let j = 0; j < d.tc.length; j++) {
    const key = d.tc[j];
    const c1 = key % Vk;
    const c0 = (key - c1) / Vk;
    const w0 = d.words[c0];
    const w1 = d.words[c1];
    const targetWord = d.words[d.tw[d.to[j]]];
    const pNew = lm.logprob([w0, w1], targetWord);
    const pOld = legacy.logprob([w0, w1], targetWord);
    assert.equal(pNew, pOld, `trigram logprob mismatch at tc[${j}] (${w0} ${w1} -> ${targetWord})`);
    triChecked++;
  }

  // Missing keys (gaps in bc/tc, boundary keys, OOV words, backoff)
  let missingChecked = 0;
  const bcSet = new Set(d.bc);
  for (let wid = 0; wid < d.words.length && missingChecked < 5000; wid++) {
    if (!bcSet.has(wid)) {
      const w0 = d.words[wid];
      const target = d.words[(wid + 7) % d.words.length];
      assert.equal(lm.logprob([w0], target), legacy.logprob([w0], target));
      missingChecked++;
    }
  }
  const tcSet = new Set(d.tc);
  let missingTriChecked = 0;
  for (let i = 0; i < 5000; i++) {
    const c0 = (i * 997) % Vk;
    const c1 = (i * 1993 + 13) % Vk;
    const k = c0 * Vk + c1;
    if (!tcSet.has(k)) {
      const w0 = d.words[c0], w1 = d.words[c1], w2 = d.words[(i * 31 + 2) % Vk];
      assert.equal(lm.logprob([w0, w1], w2), legacy.logprob([w0, w1], w2));
      missingTriChecked++;
    }
  }
  for (const [hist, w] of [
    [[], "</s>"],
    [["__oov_1__"], "__oov_2__"],
    [["__oov_1__", d.words[2]], d.words[3]],
    [[d.words[2], "__oov_1__"], "</s>"],
  ]) {
    assert.equal(lm.logprob(hist, w), legacy.logprob(hist, w));
  }

  console.log(
    `PASS: full logprob() parity (${biChecked.toLocaleString()} bigram keys, ${triChecked.toLocaleString()} trigram keys, ${missingChecked + missingTriChecked} missing keys)`
  );
  return { lm, legacy };
}

function encodeTextToPieceIds(text, pieceToId) {
  const ids = [pieceToId.get("\u2581")];
  for (const ch of text) {
    const id = ch === " " ? pieceToId.get("\u2581") : pieceToId.get(ch);
    assert.ok(id !== undefined, `character "${ch}" missing from tokenizer`);
    if (ids.length && ids[ids.length - 1] === id) ids.push(0); // CTC blank between repeated tokens
    ids.push(id);
  }
  ids.push(0);
  return ids;
}

function makeSyntheticLogp(V, pieceSeqs) {
  const T = Math.max(...pieceSeqs.map((s) => s.length));
  const lp = new Float32Array(T * V);
  lp.fill(-15.0);
  // Assign competing piece sequences with close acoustic scores so LM scores decide ranking
  for (let t = 0; t < T; t++) {
    const o = t * V;
    lp[o + 0] = -1.2; // blank
    for (let s = 0; s < pieceSeqs.length; s++) {
      const seq = pieceSeqs[s];
      const pid = t < seq.length ? seq[t] : 0;
      lp[o + pid] = Math.max(lp[o + pid], -0.55 - s * 0.04);
    }
  }
  return { lp, T };
}

function testBeamSearchParity(lm, legacy, d) {
  const tok = JSON.parse(fs.readFileSync(path.join(ROOT, "model_tiny_v8/tokenizer.json"), "utf8"));
  const pieces = tok.pieces;
  const V = pieces.length;
  const pieceToId = new Map(pieces.map((p, i) => [p, i]));

  // Pick real trigram-connected 3-word phrases from d.tc whose characters all exist in tokenizer
  const Vk = d.words.length;
  const phrases = [];
  for (let j = 0; j < d.tc.length && phrases.length < 6; j += Math.max(1, Math.floor(d.tc.length / 50))) {
    const key = d.tc[j];
    const c1 = key % Vk;
    const c0 = (key - c1) / Vk;
    const w0 = d.words[c0];
    const w1 = d.words[c1];
    const w2 = d.words[d.tw[d.to[j]]];
    if (w0 === "<s>" || w0 === "</s>" || w1 === "<s>" || w1 === "</s>" || w2 === "<s>" || w2 === "</s>") continue;
    const text = `${w0} ${w1} ${w2}`;
    if ([...text].every((ch) => ch === " " || pieceToId.has(ch))) {
      phrases.push(text);
    }
  }
  assert.ok(phrases.length >= 4, "expected at least 4 encodable trigram phrases from LM");

  const testCases = [
    [phrases[0], phrases[1]],
    [phrases[1], phrases[2], phrases[3]],
    [phrases[2], phrases[0]],
  ];

  for (let idx = 0; idx < testCases.length; idx++) {
    const seqs = testCases[idx].map((txt) => encodeTextToPieceIds(txt, pieceToId));
    const { lp, T } = makeSyntheticLogp(V, seqs);
    const outNew = beamSearch(lp, T, V, pieces, lm, { alpha: 0.25, beta: 2.0 });
    const outOld = beamSearch(lp, T, V, pieces, legacy, { alpha: 0.25, beta: 2.0 });
    assert.ok(outNew.length > 0, `expected non-empty beamSearch() transcript on case ${idx}`);
    assert.equal(outNew, outOld, `beamSearch() transcript mismatch on case ${idx}`);
  }
  console.log(`PASS: beamSearch() transcript parity (${testCases.length} sample decoding cases)`);
}

function measureCtor(Ctor, d, runs = 5) {
  if (typeof global.gc !== "function") {
    throw new Error("Run with `node --expose-gc tests/lm.test.mjs --bench` for heap benchmarks.");
  }
  const times = [];
  const retainedMB = [];
  const peakDeltaMB = [];
  let holder = null;

  for (let r = 0; r < runs; r++) {
    holder = null;
    global.gc();
    global.gc();
    const h0 = process.memoryUsage().heapUsed;
    const t0 = performance.now();
    holder = new Ctor(d);
    const dt = performance.now() - t0;
    const hPeak = process.memoryUsage().heapUsed;
    global.gc();
    const hAfter = process.memoryUsage().heapUsed;
    // Keep holder referenced past measurement
    assert.equal(holder.order, d.order);
    times.push(dt);
    retainedMB.push((hAfter - h0) / 1048576);
    peakDeltaMB.push((hPeak - h0) / 1048576);
  }
  holder = null;
  global.gc();

  const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
  return {
    runs,
    medianMs: +med(times).toFixed(2),
    medianRetainedMB: +med(retainedMB).toFixed(2),
    medianPeakDeltaMB: +med(peakDeltaMB).toFixed(2),
    times: times.map((x) => +x.toFixed(2)),
    retainedMB: retainedMB.map((x) => +x.toFixed(2)),
    peakDeltaMB: peakDeltaMB.map((x) => +x.toFixed(2)),
  };
}

function testRenormalizationAndOovFloor(d) {
  assert.equal(d.V, d.words.length, "renormalized V must equal words.length");
  let uniSum = 0;
  for (let i = 0; i < d.uni.length; i++) uniSum += d.uni[i];
  assert.equal(d.N, uniSum, "renormalized N must equal sum(uni)");
  const uniMass = (uniSum + UNK_PEN * (d.V + 1)) / (d.N + UNK_PEN * (d.V + 1));
  assert.ok(Math.abs(uniMass - 1.0) < 1e-12, `unigram mass ${uniMass} != 1.0`);

  for (let j = 0; j < Math.min(500, d.bc.length); j++) {
    const s = d.bo[j], e = d.bo[j + 1];
    let sumK = 0, direct = 0;
    for (let i = s; i < e; i++) { sumK += d.bk[i]; direct += Math.max(d.bk[i] - d.D, 0); }
    assert.equal(d.bt[j], sumK, `bigram bt[${j}] != sum(bk)`);
    assert.equal(d.bn[j], e - s, `bigram bn[${j}] != follower count`);
    const mass = (direct + d.D * d.bn[j]) / d.bt[j];
    assert.ok(Math.abs(mass - 1.0) < 1e-12, `bigram mass ${mass} != 1.0 at ${j}`);
  }
  for (let j = 0; j < Math.min(500, d.tc.length); j++) {
    const s = d.to[j], e = d.to[j + 1];
    let sumK = 0, direct = 0;
    for (let i = s; i < e; i++) { sumK += d.tk[i]; direct += Math.max(d.tk[i] - d.D, 0); }
    assert.equal(d.tt[j], sumK, `trigram tt[${j}] != sum(tk)`);
    assert.equal(d.tn[j], e - s, `trigram tn[${j}] != follower count`);
    const mass = (direct + d.D * d.tn[j]) / d.tt[j];
    assert.ok(Math.abs(mass - 1.0) < 1e-12, `trigram mass ${mass} != 1.0 at ${j}`);
  }

  const lm = new NgramLM(d);
  const oovLp = lm.logprob([d.words[2], d.words[3]], "__oov_word__");
  assert.ok(oovLp >= lm.oovFloor - 1e-12, `OOV logprob ${oovLp} dropped below floor ${lm.oovFloor}`);
  assert.ok(oovLp > -20.0, `OOV logprob ${oovLp} should not collapse to -24.957`);

  // Legacy unrenormalized LM JSON + tot === 0 guard compatibility
  const legacyPayload = {
    order: 3, D: 0.75, V: 800000, N: 35000000,
    words: ["</s>", "<s>", "नेपाल", "राम्रो"],
    uni: [100, 0, 50, 3],
    bc: [2], bo: [0, 1], bt: [0], bn: [0], bw: [3], bk: [2],
    tc: [], to: [0], tt: [], tn: [], tw: [], tk: [],
  };
  const legacyLm = new NgramLM(legacyPayload);
  const legacyOov = legacyLm.logprob(["नेपाल"], "__oov__");
  assert.ok(Number.isFinite(legacyOov) && legacyOov >= legacyLm.oovFloor - 1e-12);
  console.log("PASS: renormalized probability mass = 1.0, OOV floor, and legacy/tot=0 compatibility");
}

function loadGzipBinary(relPath) {
  const gz = fs.readFileSync(path.join(ROOT, relPath));
  const raw = zlib.gunzipSync(gz);
  const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  return parseBinaryLM(ab);
}

function testBinaryParity(dJson, lmJson) {
  const dBin = loadGzipBinary("model_tiny_v8/lm.bin.gz");

  // Verify typed-array views and single shared ArrayBuffer backing store
  const u32Keys = ["uni", "bc", "bo", "bt", "bn", "bw", "bk", "to", "tt", "tn", "tw", "tk"];
  const backing = dBin.uni.buffer;
  for (const k of u32Keys) {
    assert.ok(dBin[k] instanceof Uint32Array, `expected dBin.${k} to be Uint32Array`);
    assert.equal(dBin[k].buffer, backing, `expected dBin.${k} to share single ArrayBuffer`);
  }
  assert.ok(dBin.tc instanceof Float64Array, "expected dBin.tc to be Float64Array");
  assert.equal(dBin.tc.buffer, backing, "expected dBin.tc to share single ArrayBuffer");

  assert.equal(dBin.order, dJson.order);
  assert.equal(dBin.D, dJson.D);
  assert.equal(dBin.V, dJson.V);
  assert.equal(dBin.N, dJson.N);
  assert.equal(dBin.words.length, dJson.words.length);

  const lmBin = new NgramLM(dBin);

  // Exact logprob() parity across ALL 201,599 bigram keys
  let biChecked = 0;
  for (let j = 0; j < dJson.bc.length; j++) {
    const w0 = dJson.words[dJson.bc[j]];
    const targetWord = dJson.words[dJson.bw[dJson.bo[j]]];
    assert.equal(
      lmBin.logprob([w0], targetWord),
      lmJson.logprob([w0], targetWord),
      `binary vs JSON bigram logprob mismatch at bc[${j}]`
    );
    biChecked++;
  }

  // Exact logprob() parity across ALL 1,770,624 trigram keys
  const Vk = dJson.words.length;
  let triChecked = 0;
  for (let j = 0; j < dJson.tc.length; j++) {
    const key = dJson.tc[j];
    const c1 = key % Vk;
    const c0 = (key - c1) / Vk;
    const w0 = dJson.words[c0];
    const w1 = dJson.words[c1];
    const targetWord = dJson.words[dJson.tw[dJson.to[j]]];
    assert.equal(
      lmBin.logprob([w0, w1], targetWord),
      lmJson.logprob([w0, w1], targetWord),
      `binary vs JSON trigram logprob mismatch at tc[${j}]`
    );
    triChecked++;
  }

  // OOV / backoff parity
  for (const [hist, w] of [
    [[], "</s>"],
    [["__oov_1__"], "__oov_2__"],
    [["__oov_1__", dJson.words[2]], dJson.words[3]],
    [[dJson.words[2], "__oov_1__"], "</s>"],
  ]) {
    assert.equal(lmBin.logprob(hist, w), lmJson.logprob(hist, w));
  }

  console.log(
    `PASS: binary SLM1 vs JSON logprob() parity (${biChecked.toLocaleString()} bigram keys, ${triChecked.toLocaleString()} trigram keys)`
  );
  testBeamSearchParity(lmBin, lmJson, dJson);
}

function buildMiniSLM1Buffer(d) {
  const wordsBytes = d.words.length ? Buffer.from(d.words.join("\0"), "utf8") : Buffer.alloc(0);
  const align8 = (n) => Math.ceil(n / 8) * 8;
  const parts = [];
  const pushAligned = (buf) => {
    parts.push(buf);
    const rem = buf.length % 8;
    if (rem) parts.push(Buffer.alloc(8 - rem));
  };
  const hdr = Buffer.alloc(64);
  hdr.write("SLM1", 0, "ascii");
  hdr.writeUInt32LE(1, 4);
  hdr.writeUInt32LE(d.order, 8);
  hdr.writeUInt32LE(d.V, 12);
  hdr.writeDoubleLE(d.D, 16);
  hdr.writeUInt32LE(d.N, 24);
  hdr.writeUInt32LE(wordsBytes.length, 28);
  hdr.writeUInt32LE(d.words.length, 32);
  hdr.writeUInt32LE(d.bc.length, 36);
  hdr.writeUInt32LE(d.bw.length, 40);
  hdr.writeUInt32LE(d.tc.length, 44);
  hdr.writeUInt32LE(d.tw.length, 48);
  pushAligned(hdr);
  pushAligned(wordsBytes);
  const u32Buf = (arr) => {
    const b = Buffer.alloc(arr.length * 4);
    for (let i = 0; i < arr.length; i++) b.writeUInt32LE(arr[i], i * 4);
    return b;
  };
  const f64Buf = (arr) => {
    const b = Buffer.alloc(arr.length * 8);
    for (let i = 0; i < arr.length; i++) b.writeDoubleLE(arr[i], i * 8);
    return b;
  };
  for (const k of ["uni", "bc", "bo", "bt", "bn", "bw", "bk"]) pushAligned(u32Buf(d[k]));
  pushAligned(f64Buf(d.tc));
  for (const k of ["to", "tt", "tn", "tw", "tk"]) pushAligned(u32Buf(d[k]));
  const total = align8(parts.reduce((s, p) => s + p.length, 0));
  const out = Buffer.concat(parts);
  assert.equal(out.length, total);
  return out;
}

async function testLoadLMAndErrors() {
  const mini = {
    order: 3, D: 0.75, V: 5, N: 30,
    words: ["</s>", "<s>", "नेपाल", "राम्रो", "छ"],
    uni: [4, 0, 10, 8, 8],
    bc: [2], bo: [0, 2], bt: [10], bn: [2], bw: [3, 4], bk: [6, 4],
    tc: [2 * 5 + 3], to: [0, 1], tt: [6], tn: [1], tw: [4], tk: [5],
  };
  const binRaw = buildMiniSLM1Buffer(mini);
  const binGz = zlib.gzipSync(binRaw);
  const jsonGz = zlib.gzipSync(Buffer.from(JSON.stringify(mini), "utf8"));
  const truncatedHdrGz = zlib.gzipSync(binRaw.subarray(0, 20));
  const truncatedPayloadGz = zlib.gzipSync(binRaw.subarray(0, binRaw.length - 8));
  const badVersionRaw = Buffer.from(binRaw);
  badVersionRaw.writeUInt32LE(99, 4);
  const badVersionGz = zlib.gzipSync(badVersionRaw);

  const hits = new Map();
  const routes = new Map([
    ["/lm.bin.gz", { status: 200, body: binGz }],
    ["/lm.json.gz", { status: 200, body: jsonGz }],
    ["/trunc-hdr.bin.gz", { status: 200, body: truncatedHdrGz }],
    ["/trunc-payload.bin.gz", { status: 200, body: truncatedPayloadGz }],
    ["/bad-ver.bin.gz", { status: 200, body: badVersionGz }],
  ]);

  const server = http.createServer((req, res) => {
    hits.set(req.url, (hits.get(req.url) || 0) + 1);
    const r = routes.get(req.url);
    if (!r) {
      res.writeHead(404);
      res.end("not found");
      return;
    }
    res.writeHead(r.status, { "Content-Type": "application/octet-stream" });
    res.end(r.body);
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const base = `http://127.0.0.1:${port}`;

  try {
    clearLMCache();

    // Binary SLM1 load + cache reuse
    const lmBin1 = await loadLM(`${base}/lm.bin.gz`);
    const lmBin2 = await loadLM(`${base}/lm.bin.gz`);
    assert.strictEqual(lmBin1, lmBin2, "loadLM must reuse cached promise for binary LM");
    assert.equal(hits.get("/lm.bin.gz"), 1);

    // Legacy JSON fallback
    const lmJson = await loadLM(`${base}/lm.json.gz`);
    assert.equal(hits.get("/lm.json.gz"), 1);
    for (const h0 of ["<s>", "नेपाल", "राम्रो", "oov"]) {
      for (const h1 of ["<s>", "नेपाल", "राम्रो", "oov"]) {
        for (const w of ["</s>", "नेपाल", "राम्रो", "छ", "oov"]) {
          assert.equal(lmBin1.logprob([h0, h1], w), lmJson.logprob([h0, h1], w));
        }
      }
    }

    // 404 eviction from lmCache
    await assert.rejects(() => loadLM(`${base}/missing.bin.gz`), /LM fetch failed: 404/);
    await assert.rejects(() => loadLM(`${base}/missing.bin.gz`), /LM fetch failed: 404/);
    assert.equal(hits.get("/missing.bin.gz"), 2, "404 rejection must be evicted from lmCache");

    // Truncated header rejection + cache eviction
    await assert.rejects(() => loadLM(`${base}/trunc-hdr.bin.gz`), /SLM1.*truncated header/i);
    await assert.rejects(() => loadLM(`${base}/trunc-hdr.bin.gz`), /SLM1.*truncated header/i);
    assert.equal(hits.get("/trunc-hdr.bin.gz"), 2, "truncated header rejection must be evicted from lmCache");

    // Truncated payload rejection + cache eviction
    await assert.rejects(() => loadLM(`${base}/trunc-payload.bin.gz`), /SLM1.*truncated payload/i);
    await assert.rejects(() => loadLM(`${base}/trunc-payload.bin.gz`), /SLM1.*truncated payload/i);
    assert.equal(hits.get("/trunc-payload.bin.gz"), 2, "truncated payload rejection must be evicted from lmCache");

    // Unsupported version rejection + cache eviction
    await assert.rejects(() => loadLM(`${base}/bad-ver.bin.gz`), /Unsupported SLM1.*99/);
    await assert.rejects(() => loadLM(`${base}/bad-ver.bin.gz`), /Unsupported SLM1.*99/);
    assert.equal(hits.get("/bad-ver.bin.gz"), 2, "bad version rejection must be evicted from lmCache");

    console.log("PASS: loadLM binary SLM1, legacy JSON fallback, cache reuse, and corrupt/404 eviction");
  } finally {
    clearLMCache();
    server.close();
  }
}

async function main() {
  const runBench = process.argv.includes("--bench");
  testEdgeCases();
  await testLoadLMAndErrors();

  // The shipped LM is binary only (model_tiny_v8/lm.bin.gz); run the real-data checks on it.
  const dBinary = loadGzipBinary("model_tiny_v8/lm.bin.gz");
  // Plain-array copy so the Map-based reference implementation can index it like the old JSON LM.
  const d = Object.fromEntries(
    Object.entries(dBinary).map(([k, v]) => [k, ArrayBuffer.isView(v) ? Array.from(v) : v])
  );
  testRenormalizationAndOovFloor(d);
  if (runBench) {
    const before = measureCtor(LegacyMapNgramLM, d, 5);
    const after = measureCtor(NgramLM, d, 5);
    console.log("BENCHMARK (model_tiny_v8/lm.bin.gz):");
    console.log(JSON.stringify({ before, after }, null, 2));
  }

  const { lm, legacy } = testFullParity(d);
  testBeamSearchParity(lm, legacy, d);
  testBinaryParity(d, lm);
}

main();
