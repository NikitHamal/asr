// CTC decoding: greedy + prefix beam search with word-level n-gram shallow fusion.
import { postprocessBoundaries, greedyWithBoundaryRescore } from "./boundary.js";
export { postprocessBoundaries };

const NEG = -1e30, BLANK = 0, SP = "\u2581";
const MIN_WORD_DELTA = -1.0, MAX_WORD_DELTA = 0.0;
const lse = (a, b) => { if (a < b) { const t = a; a = b; b = t; } return b <= NEG ? a : a + Math.log1p(Math.exp(b - a)); };

function clampWordDelta(delta) {
  if (delta < MIN_WORD_DELTA) return MIN_WORD_DELTA;
  if (delta > MAX_WORD_DELTA) return MAX_WORD_DELTA;
  return delta;
}

export function piecesToText(ids, pieces) {
  return ids.map((i) => pieces[i]).join("").replaceAll(SP, " ").trim().replace(/\s+/g, " ");
}

export function greedy(logp, T, V, pieces, { postprocess = false, boundaryRules = null, rescoreMargin = null } = {}) {
  if (postprocess) {
    return greedyWithBoundaryRescore(logp, T, V, pieces, { boundaryRules, rescoreMargin });
  }
  const ids = [];
  let prev = -1;
  for (let t = 0; t < T; t++) {
    let bi = 0, bv = -Infinity;
    const o = t * V;
    for (let v = 0; v < V; v++) if (logp[o + v] > bv) { bv = logp[o + v]; bi = v; }
    if (bi !== prev && bi !== BLANK) ids.push(bi);
    prev = bi;
  }
  return piecesToText(ids, pieces);
}

function tailWords(node, n) {
  if (n <= 0 || node === null) return [];
  const out = [];
  let cur = node;
  while (cur !== null && out.length < n) {
    out.push(cur.word);
    cur = cur.prev;
  }
  out.reverse();
  return out;
}

function wordsToString(node) {
  if (node === null) return "";
  const out = [];
  let cur = node;
  while (cur !== null) {
    out.push(cur.word);
    cur = cur.prev;
  }
  out.reverse();
  return out.join(" ");
}

export function beamSearchNBest(logp, T, V, pieces, lm, { alpha = 0.25, beta = 2.0, beam = 16, topk = 12, prune = -12.0, nbest = 8 } = {}) {
  const maxB = Math.max(0, Math.floor(beam));
  const maxK = Math.min(V, Math.max(0, Math.floor(topk)));
  const topIdx = new Int32Array(Math.max(maxK, 1));
  const topVal = new Float64Array(Math.max(maxK, 1));

  const isWordStart = new Uint8Array(V);
  const cleanPiece = new Array(V);
  for (let v = 0; v < V; v++) {
    const p = pieces[v];
    if (p.startsWith(SP)) {
      isWordStart[v] = 1;
      cleanPiece[v] = p.slice(1);
    } else {
      cleanPiece[v] = p;
    }
  }

  const useFastLM = lm != null && typeof lm.logprobIds === "function" && typeof lm.wordId === "function" && lm.order <= 3;
  const bosId = useFastLM ? lm.bosId : -1;
  const eosId = useFastLM ? lm.eosId : -1;
  const histLen = lm ? lm.order - 1 : 0;

  // Flat typed-array prefix trie: each non-root node cid >= 1 has a unique parent,
  // incoming token nodeLast[cid], and sibling pointer edgeNext[cid].
  let nodeCap = Math.max(1024, Math.min(T * Math.max(1, maxB) * 4, 65536));
  let nodeLast = new Int32Array(nodeCap);
  let nodeParent = new Int32Array(nodeCap);
  let edgeHead = new Int32Array(nodeCap);
  let edgeNext = new Int32Array(nodeCap);
  let seenFrame = new Int32Array(nodeCap);
  let seenSlot = new Int32Array(nodeCap);
  nodeLast[0] = -1;
  nodeParent[0] = -1;
  edgeHead[0] = -1;
  edgeNext[0] = -1;
  let nextNodeId = 1;

  const growTrie = () => {
    const newCap = nodeCap * 2;
    const growI32 = (src) => { const dst = new Int32Array(newCap); dst.set(src); return dst; };
    nodeLast = growI32(nodeLast);
    nodeParent = growI32(nodeParent);
    edgeHead = growI32(edgeHead);
    edgeNext = growI32(edgeNext);
    seenFrame = growI32(seenFrame);
    seenSlot = growI32(seenSlot);
    nodeCap = newCap;
  };

  // Active beams (size <= max(1, maxB))
  const beamCap = Math.max(1, maxB);
  const bNode = new Int32Array(beamCap);
  const bPb = new Float64Array(beamCap);
  const bPnb = new Float64Array(beamCap);
  const bLms = new Float64Array(beamCap);
  const bProv = new Float64Array(beamCap);
  const bCurId = new Int32Array(beamCap);
  const bWords = new Array(beamCap);
  const bCur = new Array(beamCap);
  bNode[0] = 0; bPb[0] = 0; bPnb[0] = NEG; bLms[0] = 0; bProv[0] = 0; bCurId[0] = -1; bWords[0] = null; bCur[0] = "";
  let nBeams = 1;

  // Per-frame candidate pool (reused across frames, zero allocations)
  const candCap = beamCap * (Math.max(1, maxK) + 1);
  const cNode = new Int32Array(candCap);
  const cPb = new Float64Array(candCap);
  const cPnb = new Float64Array(candCap);
  const cLms = new Float64Array(candCap);
  const cProv = new Float64Array(candCap);
  const cCurId = new Int32Array(candCap);
  const cWords = new Array(candCap);
  const cCur = new Array(candCap);

  // Fixed-size top-beam selection buffers
  const topSlots = new Int32Array(beamCap);
  const topScores = new Float64Array(beamCap);

  for (let t = 0; t < T; t++) {
    const o = t * V;
    let k = 0, bestIdx = 0, bestVal = -Infinity;
    for (let v = 0; v < V; v++) {
      const lp = logp[o + v];
      if (lp > bestVal) { bestVal = lp; bestIdx = v; }
      if (maxK > 0 && lp > prune) {
        if (k < maxK) {
          let pos = k++;
          while (pos > 0 && lp > topVal[pos - 1]) {
            topVal[pos] = topVal[pos - 1];
            topIdx[pos] = topIdx[pos - 1];
            pos--;
          }
          topVal[pos] = lp;
          topIdx[pos] = v;
        } else if (lp > topVal[maxK - 1]) {
          let pos = maxK - 1;
          while (pos > 0 && lp > topVal[pos - 1]) {
            topVal[pos] = topVal[pos - 1];
            topIdx[pos] = topIdx[pos - 1];
            pos--;
          }
          topVal[pos] = lp;
          topIdx[pos] = v;
        }
      }
    }
    if (k === 0 && V > 0) { topIdx[0] = bestIdx; k = 1; }

    const frameTag = t + 1;
    let nCand = 0;
    for (let bi = 0; bi < nBeams; bi++) {
      const bId = bNode[bi];
      const pb = bPb[bi];
      const pnb = bPnb[bi];
      const lms = bLms[bi];
      const prov = bProv[bi];
      const curId = bCurId[bi];
      const words = bWords[bi];
      const cur = bCur[bi];
      const last = nodeLast[bId];
      const ptot = lse(pb, pnb);
      for (let i = 0; i < k; i++) {
        const c = topIdx[i];
        const lp = logp[o + c];
        if (c === BLANK) {
          let slot;
          if (seenFrame[bId] !== frameTag) {
            slot = nCand++;
            seenFrame[bId] = frameTag;
            seenSlot[bId] = slot;
            cNode[slot] = bId; cPb[slot] = NEG; cPnb[slot] = NEG;
            cLms[slot] = lms; cProv[slot] = prov; cCurId[slot] = curId; cWords[slot] = words; cCur[slot] = cur;
          } else {
            slot = seenSlot[bId];
          }
          cPb[slot] = lse(cPb[slot], ptot + lp);
          continue;
        }
        let cid = edgeHead[bId];
        while (cid !== -1 && nodeLast[cid] !== c) cid = edgeNext[cid];
        if (cid === -1) {
          cid = nextNodeId++;
          if (cid === nodeCap) growTrie();
          nodeLast[cid] = c;
          nodeParent[cid] = bId;
          edgeHead[cid] = -1;
          edgeNext[cid] = edgeHead[bId];
          edgeHead[bId] = cid;
        }
        let slot;
        if (seenFrame[cid] !== frameTag) {
          slot = nCand++;
          seenFrame[cid] = frameTag;
          seenSlot[cid] = slot;
          let nl = lms, nw = words, ncur = cur;
          if (isWordStart[c]) {
            if (cur) {
              if (lm) nl += prov;
              nw = { word: cur, id: curId, prev: words };
            }
            ncur = cleanPiece[c];
          } else {
            ncur = cur + cleanPiece[c];
          }
          let nprov = 0, ncurId = -1;
          if (lm && ncur) ncurId = -2; // sentinel: compute provisional score lazily if baseScore can enter top-beam
          cNode[slot] = cid; cPb[slot] = NEG; cPnb[slot] = NEG;
          cLms[slot] = nl; cProv[slot] = nprov; cCurId[slot] = ncurId; cWords[slot] = nw; cCur[slot] = ncur;
        } else {
          slot = seenSlot[cid];
        }
        if (c === last) {
          cPnb[slot] = lse(cPnb[slot], pb + lp);
          let sSlot;
          if (seenFrame[bId] !== frameTag) {
            sSlot = nCand++;
            seenFrame[bId] = frameTag;
            seenSlot[bId] = sSlot;
            cNode[sSlot] = bId; cPb[sSlot] = NEG; cPnb[sSlot] = NEG;
            cLms[sSlot] = lms; cProv[sSlot] = prov; cCurId[sSlot] = curId; cWords[sSlot] = words; cCur[sSlot] = cur;
          } else {
            sSlot = seenSlot[bId];
          }
          cPnb[sSlot] = lse(cPnb[sSlot], pnb + lp);
        } else {
          cPnb[slot] = lse(cPnb[slot], ptot + lp);
        }
      }
    }
    let nextCount = 0;
    for (let slot = 0; slot < nCand; slot++) {
      const baseScore = lse(cPb[slot], cPnb[slot]) + cLms[slot];
      if (maxB > 0) {
        if (nextCount >= maxB && baseScore <= topScores[maxB - 1]) continue;
        let slotProv = cProv[slot];
        if (cCurId[slot] === -2) {
          const nw = cWords[slot];
          const ncur = cCur[slot];
          if (useFastLM) {
            const h1 = nw !== null ? nw.id : bosId;
            const h0 = nw !== null && nw.prev !== null ? nw.prev.id : bosId;
            const wid = lm.wordId(ncur);
            cCurId[slot] = wid;
            slotProv = clampWordDelta(alpha * lm.logprobIds(h0, h1, wid) + beta);
          } else {
            cCurId[slot] = -1;
            slotProv = clampWordDelta(alpha * lm.logprob(tailWords(nw, histLen), ncur) + beta);
          }
          cProv[slot] = slotProv;
        }
        const score = baseScore + slotProv;
        if (nextCount < maxB) {
          let pos = nextCount++;
          while (pos > 0 && score > topScores[pos - 1]) {
            topScores[pos] = topScores[pos - 1];
            topSlots[pos] = topSlots[pos - 1];
            pos--;
          }
          topScores[pos] = score;
          topSlots[pos] = slot;
        } else if (score > topScores[maxB - 1]) {
          let pos = maxB - 1;
          while (pos > 0 && score > topScores[pos - 1]) {
            topScores[pos] = topScores[pos - 1];
            topSlots[pos] = topSlots[pos - 1];
            pos--;
          }
          topScores[pos] = score;
          topSlots[pos] = slot;
        }
      }
    }

    for (let bi = 0; bi < nextCount; bi++) {
      const slot = topSlots[bi];
      bNode[bi] = cNode[slot];
      bPb[bi] = cPb[slot];
      bPnb[bi] = cPnb[slot];
      bLms[bi] = cLms[slot];
      bProv[bi] = cProv[slot];
      bCurId[bi] = cCurId[slot];
      bWords[bi] = cWords[slot];
      bCur[bi] = cCur[slot];
    }
    nBeams = nextCount;
  }

  const hyps = [];
  for (let bi = 0; bi < nBeams; bi++) {
    let s = lse(bPb[bi], bPnb[bi]) + bLms[bi], ws = bWords[bi];
    const cur = bCur[bi];
    if (cur) {
      if (lm) s += bProv[bi];
      ws = { word: cur, id: bCurId[bi], prev: ws };
    }
    if (lm) {
      if (useFastLM) {
        const h1 = ws !== null ? ws.id : bosId;
        const h0 = ws !== null && ws.prev !== null ? ws.prev.id : bosId;
        s += Math.max(alpha * lm.logprobIds(h0, h1, eosId), MIN_WORD_DELTA);
      } else {
        s += Math.max(alpha * lm.logprob(tailWords(ws, histLen), "</s>"), MIN_WORD_DELTA);
      }
    }
    const ids = [];
    let nid = bNode[bi];
    while (nid > 0) {
      ids.push(nodeLast[nid]);
      nid = nodeParent[nid];
    }
    ids.reverse();
    hyps.push({ text: wordsToString(ws), ids, score: s });
  }
  hyps.sort((a, b) => b.score - a.score);
  return hyps.slice(0, Math.max(1, Math.floor(nbest)));
}

export function beamSearch(logp, T, V, pieces, lm, opts = {}) {
  const hyps = beamSearchNBest(logp, T, V, pieces, lm, { ...opts, nbest: 1 });
  return hyps.length ? hyps[0].text : "";
}

/** word-level edit distance based WER (%) used for the live sample cards */
export function wer(ref, hyp) {
  const r = ref.trim().split(/\s+/).filter(Boolean), h = hyp.trim().split(/\s+/).filter(Boolean);
  const d = Array.from({ length: r.length + 1 }, (_, i) => [i, ...Array(h.length).fill(0)]);
  for (let j = 1; j <= h.length; j++) d[0][j] = j;
  for (let i = 1; i <= r.length; i++) for (let j = 1; j <= h.length; j++)
    d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] === h[j - 1] ? 0 : 1));
  return r.length ? (100 * d[r.length][h.length]) / r.length : 0;
}
