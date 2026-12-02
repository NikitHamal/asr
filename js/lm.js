// Pruned interpolated absolute-discount word 3-gram (CSR layout). Same arithmetic as scripts/web_release.py::PrunedLM.
const UNK_PEN = 0.01;

export async function loadLM(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`LM fetch failed: ${res.status}`);
  const stream = res.body.pipeThrough(new DecompressionStream("gzip"));
  const text = await new Response(stream).text();
  return new NgramLM(JSON.parse(text));
}

function findCount(ws, ks, s, e, w) {
  let lo = s, hi = e - 1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1, v = ws[m];
    if (v === w) return ks[m];
    if (v < w) lo = m + 1; else hi = m - 1;
  }
  return 0;
}

export class NgramLM {
  constructor(d) {
    this.d = d; this.order = d.order; this.D = d.D; this.V = d.V; this.N = d.N;
    this.id = new Map(d.words.map((w, i) => [w, i]));
    this.Vk = d.words.length;
    this.bi = new Map(d.bc.map((c, j) => [c, j]));
    this.tri = new Map(d.tc.map((c, j) => [c, j]));
    this.cache = new Map();
  }

  logprob(hist, w) {
    const key = hist.join("\u0001") + "\u0002" + w;
    const hit = this.cache.get(key);
    if (hit !== undefined) return hit;
    const d = this.d, h = Array(this.order - 1).fill("<s>").concat(hist).slice(-(this.order - 1));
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
      const c = wi >= 0 ? findCount(ws, ks, s, e, wi) : 0;
      p = Math.max(c - this.D, 0) / tot + ((this.D * nt) / tot) * p;
    }
    const r = Math.log(p);
    if (this.cache.size > 400000) this.cache.clear();
    this.cache.set(key, r);
    return r;
  }
}
