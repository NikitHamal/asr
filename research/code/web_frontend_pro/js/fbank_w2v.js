// SeamlessM4T / w2v-BERT-2.0 front-end (80-bin kaldi-style fbank, povey window, 2-frame stacking, per-utterance mel mean/var norm).
// Mirrors transformers' SeamlessM4TFeatureExtractor (numpy path); verified against its output in test/fbank.test.mjs.
const b64f32 = (s) => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); };

export class W2VFbank {
  constructor(t) {
    this.nfft = t.n_fft; this.nmel = t.n_mel; this.frame = t.frame; this.hop = t.hop; this.stride = t.stride;
    this.pre = t.preemph; this.floor = t.mel_floor;
    this.win = b64f32(t.window); this.mel = b64f32(t.mel); // mel: [nfft/2+1, nmel] row-major
    const n = this.nfft; this.cos = new Float64Array(n / 2); this.sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) { this.cos[i] = Math.cos((2 * Math.PI * i) / n); this.sin[i] = -Math.sin((2 * Math.PI * i) / n); }
    this.rev = new Uint16Array(n); const bits = Math.log2(n);
    for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b); this.rev[i] = r; }
    // sparse mel filters (column-wise)
    const F = n / 2 + 1; this.cols = [];
    for (let m = 0; m < this.nmel; m++) { const idx = [], w = []; for (let k = 0; k < F; k++) { const v = this.mel[k * this.nmel + m]; if (v !== 0) { idx.push(k); w.push(v); } } this.cols.push({ idx: Int32Array.from(idx), w: Float32Array.from(w) }); }
  }
  fft(re, im) {
    const n = this.nfft, rev = this.rev;
    for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1, step = n / size;
      for (let s = 0; s < n; s += size) for (let k = 0, tw = 0; k < half; k++, tw += step) {
        const a = s + k, b = a + half, c = this.cos[tw], d = this.sin[tw];
        const tr = re[b] * c - im[b] * d, ti = re[b] * d + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
  /** @param {Float32Array} wave 16 kHz mono [-1,1] -> {data: Float32Array(T*2*nmel), frames: T} */
  features(wave) {
    const { frame, hop, nfft, nmel, pre } = this, F = nfft / 2 + 1;
    const nf = wave.length >= frame ? 1 + Math.floor((wave.length - frame) / hop) : 0;
    const nk = nf - (nf % this.stride);
    if (nk < 2) return { data: new Float32Array(0), frames: 0 };
    const mel = new Float64Array(nf * nmel), buf = new Float64Array(frame), re = new Float64Array(nfft), im = new Float64Array(nfft), p = new Float64Array(F);
    for (let f = 0; f < nf; f++) {
      let mean = 0; const o = f * hop;
      for (let i = 0; i < frame; i++) { buf[i] = wave[o + i] * 32768; mean += buf[i]; }
      mean /= frame; for (let i = 0; i < frame; i++) buf[i] -= mean;
      for (let i = frame - 1; i >= 1; i--) buf[i] -= pre * buf[i - 1]; buf[0] *= 1 - pre;
      re.fill(0); im.fill(0); for (let i = 0; i < frame; i++) re[i] = buf[i] * this.win[i];
      this.fft(re, im);
      for (let k = 0; k < F; k++) p[k] = re[k] * re[k] + im[k] * im[k];
      for (let m = 0; m < nmel; m++) { const { idx, w } = this.cols[m]; let a = 0; for (let j = 0; j < idx.length; j++) a += p[idx[j]] * w[j]; mel[f * nmel + m] = Math.log(Math.max(this.floor, a)); }
    }
    // per-mel mean / unbiased variance over all frames, then normalise
    for (let m = 0; m < nmel; m++) {
      let s = 0; for (let f = 0; f < nf; f++) s += mel[f * nmel + m]; const mu = s / nf;
      let v = 0; for (let f = 0; f < nf; f++) { const d = mel[f * nmel + m] - mu; v += d * d; } v /= Math.max(1, nf - 1);
      const is = 1 / Math.sqrt(v + 1e-7); for (let f = 0; f < nf; f++) mel[f * nmel + m] = (mel[f * nmel + m] - mu) * is;
    }
    const out = new Float32Array(nk * nmel); for (let i = 0; i < nk * nmel; i++) out[i] = mel[i]; // [nk, nmel] row-major == [nk/2, 2*nmel] stacked
    return { data: out, frames: nk / this.stride };
  }
}
