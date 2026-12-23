import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { beamSearch } from "../js/ctc.js";
import { NgramLM, parseBinaryLM } from "../js/lm.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

const NEG = -1e30, BLANK = 0, SP = "\u2581";
const MIN_WORD_DELTA = -1.0, MAX_WORD_DELTA = 0.0;
const lse = (a, b) => {
  if (a < b) { const t = a; a = b; b = t; }
  return b <= NEG ? a : a + Math.log1p(Math.exp(b - a));
};

function baselineWordDelta(lm, words, word, alpha, beta) {
  const hist = lm.order > 1 ? words.slice(-(lm.order - 1)) : [];
  const delta = alpha * lm.logprob(hist, word) + beta;
  if (delta < MIN_WORD_DELTA) return MIN_WORD_DELTA;
  if (delta > MAX_WORD_DELTA) return MAX_WORD_DELTA;
  return delta;
}

// Reference implementation of beamSearch prior to single-pass top-k and score precomputation.
function baselineBeamSearch(logp, T, V, pieces, lm, { alpha = 0.25, beta = 2.0, beam = 16, topk = 12, prune = -12.0 } = {}) {
  let beams = new Map([["", { pre: [], pb: 0, pnb: NEG, lms: 0, words: [], cur: "" }]]);
  const idx = new Int32Array(V);
  for (let t = 0; t < T; t++) {
    const o = t * V;
    for (let v = 0; v < V; v++) idx[v] = v;
    const order = Array.from(idx).sort((a, b) => logp[o + b] - logp[o + a]);
    let cand = order.slice(0, topk).filter((c) => logp[o + c] > prune);
    if (!cand.length) cand = [order[0]];
    const nxt = new Map();
    const get = (key, ref) => {
      let e = nxt.get(key);
      if (!e) { e = { pre: ref.pre, pb: NEG, pnb: NEG, lms: ref.lms, words: ref.words, cur: ref.cur }; nxt.set(key, e); }
      return e;
    };
    for (const [key, b] of beams) {
      const ptot = lse(b.pb, b.pnb);
      for (const c of cand) {
        const lp = logp[o + c];
        if (c === BLANK) { const e = get(key, b); e.pb = lse(e.pb, ptot + lp); continue; }
        const last = b.pre.length ? b.pre[b.pre.length - 1] : -1;
        const nkey = key === "" ? String(c) : key + "," + c;
        if (!nxt.has(nkey)) {
          const piece = pieces[c];
          let nl = b.lms, nw = b.words, ncur = b.cur;
          if (piece.startsWith(SP)) {
            if (b.cur) {
              if (lm) nl += baselineWordDelta(lm, b.words, b.cur, alpha, beta);
              nw = b.words.concat([b.cur]);
            }
            ncur = piece.slice(1);
          } else ncur = b.cur + piece;
          nxt.set(nkey, { pre: b.pre.concat([c]), pb: NEG, pnb: NEG, lms: nl, words: nw, cur: ncur });
        }
        const e = nxt.get(nkey);
        if (c === last) {
          e.pnb = lse(e.pnb, b.pb + lp);
          const s = get(key, b);
          s.pnb = lse(s.pnb, b.pnb + lp);
        } else e.pnb = lse(e.pnb, ptot + lp);
      }
    }
    const rankScore = (e) => lse(e.pb, e.pnb) + e.lms + (lm && e.cur ? baselineWordDelta(lm, e.words, e.cur, alpha, beta) : 0);
    beams = new Map([...nxt.entries()].sort((x, y) => rankScore(y[1]) - rankScore(x[1])).slice(0, beam));
  }
  // Beams that crossed an all -Infinity frame score exactly NEG; keep the best one, not "".
  let best = "", bs = -Infinity;
  for (const b of beams.values()) {
    let s = lse(b.pb, b.pnb) + b.lms, ws = b.words;
    if (b.cur) { if (lm) s += baselineWordDelta(lm, ws, b.cur, alpha, beta); ws = ws.concat([b.cur]); }
    if (lm) {
      const hist = lm.order > 1 ? ws.slice(-(lm.order - 1)) : [];
      s += Math.max(alpha * lm.logprob(hist, "</s>"), MIN_WORD_DELTA);
    }
    if (s > bs) { bs = s; best = ws.join(" "); }
  }
  return best;
}

// Mulberry32 deterministic PRNG
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Deterministic mock word n-gram LM
function makeMockLM() {
  return {
    order: 3,
    logprob(hist, word) {
      let h = 2166136261 >>> 0;
      const s = hist.join("|") + "->" + word;
      for (let i = 0; i < s.length; i++) {
        h ^= s.charCodeAt(i);
        h = Math.imul(h, 16777619) >>> 0;
      }
      return -1.0 - (h % 1000) / 100.0;
    },
  };
}

// Generate realistic CTC log-softmax distributions with occasional peaks, blanks, and noise
function generateLogProbs(T, V, seed) {
  const rng = mulberry32(seed);
  const logp = new Float32Array(T * V);
  for (let t = 0; t < T; t++) {
    const o = t * V;
    let maxVal = -Infinity;
    for (let v = 0; v < V; v++) {
      let val = -14.0 + rng() * 3.0;
      logp[o + v] = val;
      if (val > maxVal) maxVal = val;
    }
    // Inject a few active tokens above prune threshold
    const nActive = 4 + Math.floor(rng() * 14);
    for (let a = 0; a < nActive; a++) {
      const idx = a === 0 ? 0 : Math.floor(rng() * V);
      const val = -0.1 - rng() * 9.0;
      logp[o + idx] = val;
      if (val > maxVal) maxVal = val;
    }
    // Log-softmax normalize
    let sumExp = 0;
    for (let v = 0; v < V; v++) sumExp += Math.exp(logp[o + v] - maxVal);
    const lseRow = maxVal + Math.log(sumExp);
    for (let v = 0; v < V; v++) logp[o + v] -= lseRow;
  }
  return logp;
}

const pieces512 = JSON.parse(fs.readFileSync(path.join(repoRoot, "model_tiny_v8/tokenizer.json"), "utf8")).pieces;
const pieces103 = pieces512.slice(0, 103);
assert.equal(pieces512.length, 512, "Expected V=512 for Tiny v5");
assert.equal(pieces103.length, 103, "Expected a 103-piece sub-vocabulary");

const mockLM = makeMockLM();
let passed = 0;

function runCase(name, fn) {
  fn();
  passed++;
  console.log(`PASS: ${name}`);
}

// 1. V=512 deterministic equivalence across multiple seeds, with and without LM
runCase("V=512 equivalence (no LM and mock LM)", () => {
  for (const seed of [1, 42, 1337, 2026]) {
    const T = 80;
    const logp = generateLogProbs(T, 512, seed);
    assert.equal(beamSearch(logp, T, 512, pieces512, null), baselineBeamSearch(logp, T, 512, pieces512, null));
    assert.equal(beamSearch(logp, T, 512, pieces512, mockLM), baselineBeamSearch(logp, T, 512, pieces512, mockLM));
  }
});

// 2. V=103 deterministic equivalence across multiple seeds, with and without LM
runCase("V=103 equivalence (no LM and mock LM)", () => {
  for (const seed of [7, 99, 512, 4096]) {
    const T = 80;
    const logp = generateLogProbs(T, 103, seed);
    assert.equal(beamSearch(logp, T, 103, pieces103, null), baselineBeamSearch(logp, T, 103, pieces103, null));
    assert.equal(beamSearch(logp, T, 103, pieces103, mockLM), baselineBeamSearch(logp, T, 103, pieces103, mockLM));
  }
});

// 3. All-pruned frames (all logp <= prune), including ties at argmax and -Infinity frame
runCase("All-pruned frames and argmax fallback with ties", () => {
  const T = 6, V = 103;
  const logp = new Float32Array(T * V);
  logp.fill(-20.0);
  // Frame 0: unique argmax below prune
  logp[0 * V + 10] = -12.0; // equal to prune (-12.0), so pruned -> argmax fallback
  // Frame 1: tied argmax below prune (tokens 5 and 20 both -13.5 -> lowest index 5 must win)
  logp[1 * V + 5] = -13.5;
  logp[1 * V + 20] = -13.5;
  // Frame 2: all equal at -15.0 (index 0 blank must win)
  for (let v = 0; v < V; v++) logp[2 * V + v] = -15.0;
  // Frame 3: normal frame above prune
  logp[3 * V + 12] = -0.2;
  logp[3 * V + 15] = -0.5;
  // Frame 4: all -Infinity (index 0 must win)
  for (let v = 0; v < V; v++) logp[4 * V + v] = -Infinity;
  // Frame 5: tied argmax at -12.001 (tokens 17 and 42)
  logp[5 * V + 17] = -12.001;
  logp[5 * V + 42] = -12.001;

  assert.equal(beamSearch(logp, T, V, pieces103, null), baselineBeamSearch(logp, T, V, pieces103, null));
  assert.equal(beamSearch(logp, T, V, pieces103, mockLM), baselineBeamSearch(logp, T, V, pieces103, mockLM));
});

// 5. Tied log-probabilities within top-k and across top-k cutoff boundary
runCase("Tied log-probabilities within and across top-k boundary", () => {
  const T = 12, V = 512;
  const logp = new Float32Array(T * V);
  logp.fill(-18.0);
  for (let t = 0; t < T; t++) {
    const o = t * V;
    // 5 tokens tied at -1.0, 20 tokens tied at -2.0 (crossing topk=12 boundary), 10 tied at -3.0
    for (let i = 0; i < 5; i++) logp[o + ((t * 7 + i * 13) % V)] = -1.0;
    for (let i = 0; i < 20; i++) logp[o + ((t * 11 + i * 17 + 3) % V)] = -2.0;
    for (let i = 0; i < 10; i++) logp[o + ((t * 19 + i * 23 + 5) % V)] = -3.0;
  }
  assert.equal(beamSearch(logp, T, V, pieces512, null), baselineBeamSearch(logp, T, V, pieces512, null));
  assert.equal(beamSearch(logp, T, V, pieces512, mockLM), baselineBeamSearch(logp, T, V, pieces512, mockLM));
});

// 6. Edge cases: V < topk, topk = 0, topk < 0, T = 0
runCase("Edge cases: V < topk, topk <= 0, T = 0", () => {
  const smallPieces = ["<blank>", "\u2581a", "b", "\u2581c"];
  const T = 10, V = smallPieces.length;
  const logp = generateLogProbs(T, V, 777);

  // V < topk (V=4, topk=12)
  assert.equal(
    beamSearch(logp, T, V, smallPieces, mockLM, { topk: 12 }),
    baselineBeamSearch(logp, T, V, smallPieces, mockLM, { topk: 12 })
  );

  // topk = 0 -> falls back to argmax per frame, matches baseline topk=0
  assert.equal(
    beamSearch(logp, T, V, smallPieces, mockLM, { topk: 0 }),
    baselineBeamSearch(logp, T, V, smallPieces, mockLM, { topk: 0 })
  );

  // topk < 0 -> safe without out-of-bounds writes, falls back to argmax (same as topk=0)
  assert.equal(
    beamSearch(logp, T, V, smallPieces, mockLM, { topk: -5 }),
    beamSearch(logp, T, V, smallPieces, mockLM, { topk: 0 })
  );

  // T = 0 -> empty string
  assert.equal(beamSearch(new Float32Array(0), 0, V, smallPieces, mockLM), "");
});

// 7. Regression: no OOV word merges, no common-syllable over-splits, provisional cur ranking, bounded EOS
runCase("Bounded OOV scoring, no syllable over-splits, and provisional cur ranking", () => {
  const mkLM = (scores) => ({
    order: 3,
    logprob(_hist, w) { return Object.prototype.hasOwnProperty.call(scores, w) ? scores[w] : -17.25; },
  });

  // No OOV word merges
  {
    const pcs = ["<blank>", "\u2581ओओभी", "घर", "\u2581घर"];
    const lp = new Float32Array(3 * pcs.length).fill(-12.0);
    lp[0 * 4 + 1] = -0.05;
    lp[1 * 4 + 0] = -0.05;
    lp[2 * 4 + 3] = -0.20; // spaced
    lp[2 * 4 + 2] = -1.40; // merged
    const lm = mkLM({ "घर": -4.0, "</s>": -2.5 });
    assert.equal(beamSearch(lp, 3, pcs.length, pcs, lm, { alpha: 0.25, beta: 2.0, beam: 4 }), "ओओभी घर");
  }

  // No common-syllable over-splits
  {
    const pcs = ["<blank>", "\u2581कान", "ति", "\u2581ति", "कानी", "\u2581कानी"];
    const V = pcs.length;
    const lp = new Float32Array(5 * V).fill(-12.0);
    lp[0 * V + 1] = -0.05;
    lp[1 * V + 0] = -0.05;
    lp[2 * V + 2] = -0.10; lp[2 * V + 3] = -1.40;
    lp[3 * V + 0] = -0.05;
    lp[4 * V + 4] = -0.10; lp[4 * V + 5] = -1.40;
    const lm = mkLM({ "कान": -2.0, "ति": -2.0, "कानी": -2.0, "</s>": -2.0 });
    assert.equal(beamSearch(lp, 5, V, pcs, lm, { alpha: 0.25, beta: 2.5, beam: 8 }), "कानतिकानी");
  }

  // Provisional cur ranking keeps spaced IV prefix ahead of deferred-OOV unspaced prefix under beam=1
  {
    const pcs = ["<blank>", "\u2581म", "घर", "\u2581घर"];
    const lp = new Float32Array(3 * pcs.length).fill(-12.0);
    lp[0 * 4 + 1] = -0.05;
    lp[1 * 4 + 0] = -0.05;
    lp[2 * 4 + 3] = -0.50; // spaced IV
    lp[2 * 4 + 2] = -0.45; // unspaced OOV ("मघर")
    const lm = mkLM({ "म": -3.0, "घर": -3.0, "</s>": -2.0 });
    assert.equal(beamSearch(lp, 3, pcs.length, pcs, lm, { alpha: 0.25, beta: 1.0, beam: 1 }), "म घर");
  }

  // Bounded </s> scoring when final word is OOV and </s> is missing/low-prob
  {
    const pcs = ["<blank>", "\u2581ओओभी"];
    const lp = new Float32Array(1 * 2);
    lp[0] = -5.0; lp[1] = -0.1;
    const lm = mkLM({});
    assert.equal(beamSearch(lp, 1, 2, pcs, lm, { alpha: 0.25, beta: 2.0, beam: 2 }), "ओओभी");
  }
});

// 8. NgramLM order !== 3 parity (order = 1, 2) with beamSearch
runCase("NgramLM order !== 3 (unigram & bigram) parity", () => {
  const baseData = {
    D: 0.75, V: 5, N: 30,
    words: ["</s>", "<s>", "a", "b", "c"],
    uni: [4, 0, 10, 8, 8],
    bc: [2], bo: [0, 2], bt: [10], bn: [2], bw: [3, 4], bk: [6, 4],
    tc: [2 * 5 + 3], to: [0, 1], tt: [6], tn: [1], tw: [4], tk: [5],
  };
  const smallPieces = ["<blank>", "\u2581a", "\u2581b", "\u2581c"];
  const T = 16, V = smallPieces.length;
  const logp = generateLogProbs(T, V, 1234);
  for (const order of [1, 2]) {
    const lm = new NgramLM({ ...baseData, order });
    assert.equal(
      beamSearch(logp, T, V, smallPieces, lm),
      baselineBeamSearch(logp, T, V, smallPieces, lm)
    );
  }
});

// 9. 500-frame parity and latency regression check (beam-search-decode-ms < 30 ms)
runCase("500-frame parity and latency regression (< 30 ms)", () => {
  const lmRaw = zlib.gunzipSync(fs.readFileSync(path.join(repoRoot, "model_tiny_v8/lm.bin.gz")));
  const lmData = parseBinaryLM(lmRaw.buffer.slice(lmRaw.byteOffset, lmRaw.byteOffset + lmRaw.byteLength));
  const realLM = new NgramLM(lmData);
  const T = 500, V = 512;
  const logp = generateLogProbs(T, V, 2026);

  // Exact output parity against baselineBeamSearch
  const outReal = beamSearch(logp, T, V, pieces512, realLM);
  const baseReal = baselineBeamSearch(logp, T, V, pieces512, realLM);
  assert.equal(outReal, baseReal, "500-frame real NgramLM transcript mismatch");
  assert.equal(beamSearch(logp, T, V, pieces512, mockLM), baselineBeamSearch(logp, T, V, pieces512, mockLM), "500-frame mock LM mismatch");
  assert.equal(beamSearch(logp, T, V, pieces512, null), baselineBeamSearch(logp, T, V, pieces512, null), "500-frame no-LM mismatch");

  // Warm up JIT, then measure median 500-frame decode latency
  for (let i = 0; i < 3; i++) beamSearch(logp, T, V, pieces512, realLM);
  const times = [];
  for (let i = 0; i < 5; i++) {
    const t0 = performance.now();
    beamSearch(logp, T, V, pieces512, realLM);
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const medianMs = times[Math.floor(times.length / 2)];
  console.log(`  beam-search-decode-ms (T=500, V=512, median of 5): ${medianMs.toFixed(2)} ms`);
  assert.ok(medianMs < 30, `Expected beam-search-decode-ms < 30 ms, got ${medianMs.toFixed(2)} ms`);
});
console.log(`\nAll ${passed} test suites passed!`);
