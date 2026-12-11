// Deterministic, character-preserving Nepali word-boundary post-processor.
// Word-boundary rules shared via data/boundary-rules.v1.json.
import { DEFAULT_BOUNDARY_RULES } from "./boundary-rules.js";

const BLANK = 0;
const SP = "\u2581";
const DEVA_WORD = /^[\u0900-\u0963\u0971-\u097f]+$/;

function compileRules(raw) {
  const src = raw || DEFAULT_BOUNDARY_RULES;
  return {
    raw: src,
    schemaVersion: String(src.schema_version || "boundary-rules.v1"),
    postpositionsAttach: new Set(src.postpositions_attach || []),
    postpositionsContextual: new Set(src.postpositions_contextual || []),
    noAttachPrev: new Set(src.no_attach_prev || []),
    auxBareChhaStems: new Set(src.aux_bare_chha_stems || []),
    keepMergedAux: new Set(src.keep_merged_aux || []),
    keepSplitPost: new Set(src.keep_split_postposition_pairs || []),
    mergePairs: new Set(src.merge_pairs || []),
  };
}

let CACHED_RULES = compileRules(DEFAULT_BOUNDARY_RULES);

export function setBoundaryRules(rules) {
  if (!rules || typeof rules !== "object") return CACHED_RULES;
  CACHED_RULES = compileRules(rules);
  return CACHED_RULES;
}

export async function loadBoundaryRules(url = "data/boundary-rules.v1.json") {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
  const rules = await resp.json();
  return setBoundaryRules(rules);
}

function ensureRules(rules) {
  if (!rules) return CACHED_RULES;
  if (rules.mergePairs instanceof Set) return rules;
  return compileRules(rules);
}

function isDevaWord(w) {
  return Boolean(w) && DEVA_WORD.test(w);
}

function makeAcousticGates(keepSpaceMargins, splitGaps, rescoreMargin) {
  const margin = Number(rescoreMargin);
  return {
    allowMerge(wordIdx) {
      if (wordIdx >= 0 && wordIdx < keepSpaceMargins.length) {
        const m = keepSpaceMargins[wordIdx];
        if (m !== null && m !== undefined && m > margin) return false;
      }
      return true;
    },
    allowSplit(wordIdx, charOffset) {
      if (wordIdx >= 0 && wordIdx < splitGaps.length) {
        const gap = splitGaps[wordIdx].get(charOffset);
        if (gap !== undefined && gap > margin) return false;
      }
      return true;
    },
  };
}

export function postprocessBoundaries(text, rules = null, gates = null) {
  const trimmed = String(text || "").trim();
  if (!trimmed) return "";
  const words = trimmed.split(/\s+/);
  const r = ensureRules(rules);

  // Pass 1: Split mistakenly merged auxiliary/verbal sequences (1-to-3 and 1-to-2).
  const expanded = [];
  for (let idx = 0; idx < words.length; idx++) {
    const w = words[idx];
    if (w.endsWith("पर्नेछ") && w.length > "पर्नेछ".length + 1 && !r.keepMergedAux.has(w)) {
      const stemLen = w.length - "पर्नेछ".length;
      const chhaOff = w.length - 1;
      const allowParne = !gates || gates.allowSplit(idx, stemLen);
      const allowChha = !gates || gates.allowSplit(idx, chhaOff);
      if (allowParne && allowChha) {
        expanded.push([w.slice(0, stemLen), null]);
        expanded.push(["पर्ने", null]);
        expanded.push(["छ", idx]);
      } else if (allowChha) {
        expanded.push([w.slice(0, chhaOff), null]);
        expanded.push(["छ", idx]);
      } else {
        expanded.push([w, idx]);
      }
    } else if (w.endsWith("नुपर्ने") && w.length > "पर्ने".length + 1 && !r.keepMergedAux.has(w)) {
      const stemLen = w.length - "पर्ने".length;
      if (!gates || gates.allowSplit(idx, stemLen)) {
        expanded.push([w.slice(0, stemLen), null]);
        expanded.push(["पर्ने", idx]);
      } else {
        expanded.push([w, idx]);
      }
    } else if (w.endsWith("छ") && w.length > 2 && !r.keepMergedAux.has(w) && r.auxBareChhaStems.has(w.slice(0, -1))) {
      const stemLen = w.length - 1;
      if (!gates || gates.allowSplit(idx, stemLen)) {
        expanded.push([w.slice(0, stemLen), null]);
        expanded.push(["छ", idx]);
      } else {
        expanded.push([w, idx]);
      }
    } else {
      expanded.push([w, idx]);
    }
  }

  // Pass 2: Merge high-confidence compounds and attach standalone Nepali postpositions.
  const out = [];
  for (let i = 0; i < expanded.length; i++) {
    const [w, origIdx] = expanded[i];
    if (out.length > 0) {
      const prevEntry = out[out.length - 1];
      const prev = prevEntry[0];
      const prevOrigIdx = prevEntry[1];
      const pair = prev + " " + w;
      let shouldMerge = false;
      if (r.mergePairs.has(pair)) {
        shouldMerge = true;
      } else if (
        r.postpositionsAttach.has(w) &&
        prev.length >= 2 &&
        isDevaWord(prev) &&
        !r.noAttachPrev.has(prev) &&
        !r.keepSplitPost.has(pair)
      ) {
        shouldMerge = true;
      }
      if (shouldMerge) {
        if (!gates || prevOrigIdx === null || gates.allowMerge(prevOrigIdx)) {
          out[out.length - 1] = [prev + w, origIdx];
          continue;
        }
      }
    }
    out.push([w, origIdx]);
  }

  return out.map((x) => x[0]).join(" ");
}

export function greedyWithBoundaryRescore(logp, T, V, pieces, { boundaryRules = null, rescoreMargin = null } = {}) {
  if (T <= 0 || V <= 0) return "";
  const spId = pieces.indexOf(SP);
  const bareIds = new Map();
  const spIds = new Map();
  for (let i = 2; i < V; i++) {
    const p = pieces[i];
    if (p === SP) continue;
    if (p.startsWith(SP)) spIds.set(p.slice(1), i);
    else bareIds.set(p, i);
  }
  const bareToSp = new Map();
  const spToBare = new Map();
  for (const [k, bi] of bareIds) {
    const si = spIds.get(k);
    if (si !== undefined) {
      bareToSp.set(bi, si);
      spToBare.set(si, bi);
    }
  }

  const emitted = [];
  const frameMax = new Float64Array(T);
  let prev = -1;
  for (let t = 0; t < T; t++) {
    const o = t * V;
    let bi = 0;
    let bv = logp[o];
    for (let v = 1; v < V; v++) {
      const val = logp[o + v];
      if (val > bv) {
        bv = val;
        bi = v;
      }
    }
    frameMax[t] = bv;
    if (bi !== prev && bi !== BLANK) emitted.push([t, bi, bv]);
    prev = bi;
  }
  if (emitted.length === 0) return "";

  const words = [];
  const wordPieces = [];
  const keepSpaceMargins = [];

  let curWord = "";
  let curPieces = [];
  let pendingSpMargin = null;

  for (let i = 0; i < emitted.length; i++) {
    const [t, tokId, bv] = emitted[i];
    const p = pieces[tokId];
    if (p === SP) {
      if (curWord) {
        words.push(curWord);
        wordPieces.push(curPieces);
        curWord = "";
        curPieces = [];
      }
      const m = bv - logp[t * V + BLANK];
      pendingSpMargin = pendingSpMargin === null ? m : Math.min(pendingSpMargin, m);
      continue;
    }

    if (p.startsWith(SP)) {
      const sub = p.slice(1);
      if (curWord) {
        words.push(curWord);
        wordPieces.push(curPieces);
        curWord = "";
        curPieces = [];
      }
      if (words.length > 0) {
        const bareAlt = spToBare.get(tokId);
        const mSp = bareAlt !== undefined ? bv - logp[t * V + bareAlt] : null;
        if (pendingSpMargin !== null && mSp !== null) {
          keepSpaceMargins.push(Math.min(pendingSpMargin, mSp));
        } else if (pendingSpMargin !== null) {
          keepSpaceMargins.push(pendingSpMargin);
        } else {
          keepSpaceMargins.push(mSp);
        }
      }
      pendingSpMargin = null;
      curWord = sub;
      curPieces = [[0, t, tokId, bv]];
    } else {
      if (!curWord && words.length > 0) {
        keepSpaceMargins.push(pendingSpMargin);
        pendingSpMargin = null;
      } else if (!curWord) {
        pendingSpMargin = null;
      }
      const off = curWord.length;
      curPieces.push([off, t, tokId, bv]);
      curWord += p;
    }
  }
  if (curWord) {
    words.push(curWord);
    wordPieces.push(curPieces);
  }

  const rawText = words.join(" ");
  if (rescoreMargin === null || rescoreMargin === undefined || rescoreMargin <= 0) {
    return postprocessBoundaries(rawText, boundaryRules);
  }

  const splitGaps = [];
  for (let wi = 0; wi < wordPieces.length; wi++) {
    const pcs = wordPieces[wi];
    const gaps = new Map();
    for (let k = 1; k < pcs.length; k++) {
      const [off, tP, tokId, bv] = pcs[k];
      const tPrev = pcs[k - 1][1];
      let bestGap = Infinity;
      const spAlt = bareToSp.get(tokId);
      if (spAlt !== undefined) {
        const g = bv - logp[tP * V + spAlt];
        if (g < bestGap) bestGap = g;
      }
      if (spId >= 0) {
        for (let tf = tPrev; tf <= tP; tf++) {
          const g = frameMax[tf] - logp[tf * V + spId];
          if (g < bestGap) bestGap = g;
        }
      }
      if (Number.isFinite(bestGap)) gaps.set(off, bestGap);
    }
    splitGaps.push(gaps);
  }

  const gates = makeAcousticGates(keepSpaceMargins, splitGaps, rescoreMargin);
  return postprocessBoundaries(rawText, boundaryRules, gates);
}
