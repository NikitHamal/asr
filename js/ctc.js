// CTC decoding: greedy + prefix beam search with word-level n-gram shallow fusion (port of shrota3/decode.py).
const NEG = -1e30, BLANK = 0, SP = "\u2581";
const lse = (a, b) => { if (a < b) { const t = a; a = b; b = t; } return b <= NEG ? a : a + Math.log1p(Math.exp(b - a)); };

export function piecesToText(ids, pieces) {
  return ids.map((i) => pieces[i]).join("").replaceAll(SP, " ").trim().replace(/\s+/g, " ");
}

export function greedy(logp, T, V, pieces) {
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

export function beamSearch(logp, T, V, pieces, lm, { alpha = 0.25, beta = 2.0, beam = 16, topk = 12, prune = -12.0 } = {}) {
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
              if (lm) nl += alpha * lm.logprob(b.words.slice(-(lm.order - 1)), b.cur) + beta;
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
    beams = new Map([...nxt.entries()].sort((x, y) => (lse(y[1].pb, y[1].pnb) + y[1].lms) - (lse(x[1].pb, x[1].pnb) + x[1].lms)).slice(0, beam));
  }
  let best = "", bs = NEG;
  for (const b of beams.values()) {
    let s = lse(b.pb, b.pnb) + b.lms, ws = b.words;
    if (b.cur) { if (lm) s += alpha * lm.logprob(ws.slice(-(lm.order - 1)), b.cur) + beta; ws = ws.concat([b.cur]); }
    if (lm) s += alpha * lm.logprob(ws.slice(-(lm.order - 1)), "</s>");
    if (s > bs) { bs = s; best = ws.join(" "); }
  }
  return best;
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
