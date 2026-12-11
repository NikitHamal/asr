// 16 kHz, 80-bin causal log-mel (n_fft 400, hop 160, fmin 20, fmax 7600, Slaney-area-normalised triangles) + global CMVN.
// Uses an exact 400-point mixed-radix real-to-complex FFT (200-pt 8x5x5 Cooley-Tukey + Hermitian unpack).
export const SAMPLE_RATE = 16000;
export const N_FFT = 400;
export const HOP_LENGTH = 160;
export const HISTORY_SAMPLES = N_FFT - HOP_LENGTH; // 240
export const N_MELS = 80;
const N_FREQ = N_FFT / 2 + 1; // 201
const HALF_FFT = N_FFT / 2; // 200
const FMIN = 20.0;
const FMAX = 7600.0;
const SQRT1_2 = Math.SQRT1_2;
const C5_1 = Math.cos((2 * Math.PI) / 5), S5_1 = Math.sin((2 * Math.PI) / 5);
const C5_2 = Math.cos((4 * Math.PI) / 5), S5_2 = Math.sin((4 * Math.PI) / 5);

const hz2mel = (f) => 2595.0 * Math.log10(1.0 + f / 700.0);
const mel2hz = (m) => 700.0 * 10.0 ** (m / 2595.0) - 700.0;

let T = null;

function tables() {
  if (T) return T;
  const win = new Float64Array(N_FFT);
  for (let n = 0; n < N_FFT; n++) win[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT); // periodic Hann

  const tw200Re = new Float64Array(HALF_FFT), tw200Im = new Float64Array(HALF_FFT);
  for (let n1 = 0; n1 < 25; n1++) {
    for (let k2 = 0; k2 < 8; k2++) {
      const a = (2 * Math.PI * n1 * k2) / HALF_FFT;
      tw200Re[n1 * 8 + k2] = Math.cos(a);
      tw200Im[n1 * 8 + k2] = -Math.sin(a);
    }
  }
  const tw25Re = new Float64Array(25), tw25Im = new Float64Array(25);
  for (let p1 = 0; p1 < 5; p1++) {
    for (let q2 = 0; q2 < 5; q2++) {
      const a = (2 * Math.PI * p1 * q2) / 25;
      tw25Re[p1 * 5 + q2] = Math.cos(a);
      tw25Im[p1 * 5 + q2] = -Math.sin(a);
    }
  }
  const tw400Re = new Float64Array(100), tw400Im = new Float64Array(100);
  for (let k = 0; k < 100; k++) {
    const a = (2 * Math.PI * k) / N_FFT;
    tw400Re[k] = Math.cos(a);
    tw400Im[k] = -Math.sin(a);
  }

  // Slaney-area-normalised triangular mel filterbank
  const fft = Float64Array.from({ length: N_FREQ }, (_, i) => (i * SAMPLE_RATE) / 2 / (N_FREQ - 1));
  const mmin = hz2mel(FMIN), mmax = hz2mel(FMAX);
  const hz = Float64Array.from({ length: N_MELS + 2 }, (_, i) => mel2hz(mmin + ((mmax - mmin) * i) / (N_MELS + 1)));
  const fb = [];
  for (let i = 0; i < N_MELS; i++) {
    const l = hz[i], c = hz[i + 1], r = hz[i + 2], en = 2.0 / Math.max(r - l, 1e-8), idx = [], w = [];
    for (let k = 0; k < N_FREQ; k++) {
      const v = Math.max(0, Math.min((fft[k] - l) / Math.max(c - l, 1e-8), (r - fft[k]) / Math.max(r - c, 1e-8))) * en;
      if (v > 0) { idx.push(k); w.push(v); }
    }
    fb.push({ idx: Int32Array.from(idx), w: Float32Array.from(w) });
  }

  const stageRe = new Float64Array(HALF_FFT), stageIm = new Float64Array(HALF_FFT);
  const zRe = new Float64Array(HALF_FFT), zIm = new Float64Array(HALF_FFT);
  const t25Re = new Float64Array(25), t25Im = new Float64Array(25);
  const p = new Float64Array(N_FREQ);

  return (T = { win, tw200Re, tw200Im, tw25Re, tw25Im, tw400Re, tw400Im, fb, stageRe, stageIm, zRe, zIm, t25Re, t25Im, p });
}

/** Exact 400-point real-to-complex FFT power spectrum (bins 0..200) via 200-pt 8x5x5 Cooley-Tukey. */
function fft400Power(x, off, t) {
  const { win, tw200Re, tw200Im, tw25Re, tw25Im, tw400Re, tw400Im, stageRe, stageIm, zRe, zIm, t25Re, t25Im, p } = t;

  // Stage 1: Pack windowed 400-sample real frame into 200 complex values z[n] = x[2n] + i*x[2n+1],
  // run 25 radix-8 butterflies (stride 25), and apply W_200 twiddles.
  for (let n1 = 0; n1 < 25; n1++) {
    const b = n1 << 1, xo = off + b;
    const r0 = x[xo] * win[b],             i0 = x[xo + 1] * win[b + 1];
    const r1 = x[xo + 50] * win[b + 50],   i1 = x[xo + 51] * win[b + 51];
    const r2 = x[xo + 100] * win[b + 100], i2 = x[xo + 101] * win[b + 101];
    const r3 = x[xo + 150] * win[b + 150], i3 = x[xo + 151] * win[b + 151];
    const r4 = x[xo + 200] * win[b + 200], i4 = x[xo + 201] * win[b + 201];
    const r5 = x[xo + 250] * win[b + 250], i5 = x[xo + 251] * win[b + 251];
    const r6 = x[xo + 300] * win[b + 300], i6 = x[xo + 301] * win[b + 301];
    const r7 = x[xo + 350] * win[b + 350], i7 = x[xo + 351] * win[b + 351];

    // Even 4-point FFT (0, 2, 4, 6)
    const e0r = r0 + r4, e0i = i0 + i4, e1r = r0 - r4, e1i = i0 - i4;
    const e2r = r2 + r6, e2i = i2 + i6, e3r = r2 - r6, e3i = i2 - i6;
    const E0r = e0r + e2r, E0i = e0i + e2i, E2r = e0r - e2r, E2i = e0i - e2i;
    const E1r = e1r + e3i, E1i = e1i - e3r, E3r = e1r - e3i, E3i = e1i + e3r;

    // Odd 4-point FFT (1, 3, 5, 7)
    const o0r = r1 + r5, o0i = i1 + i5, o1r = r1 - r5, o1i = i1 - i5;
    const o2r = r3 + r7, o2i = i3 + i7, o3r = r3 - r7, o3i = i3 - i7;
    const O0r = o0r + o2r, O0i = o0i + o2i, O2r = o0r - o2r, O2i = o0i - o2i;
    const O1r = o1r + o3i, O1i = o1i - o3r, O3r = o1r - o3i, O3i = o1i + o3r;

    // Combine with W_8^k
    const t1r = SQRT1_2 * (O1r + O1i), t1i = SQRT1_2 * (O1i - O1r);
    const t2r = O2i,                   t2i = -O2r;
    const t3r = SQRT1_2 * (O3i - O3r), t3i = -SQRT1_2 * (O3r + O3i);

    const y0r = E0r + O0r, y0i = E0i + O0i, y4r = E0r - O0r, y4i = E0i - O0i;
    const y1r = E1r + t1r, y1i = E1i + t1i, y5r = E1r - t1r, y5i = E1i - t1i;
    const y2r = E2r + t2r, y2i = E2i + t2i, y6r = E2r - t2r, y6i = E2i - t2i;
    const y3r = E3r + t3r, y3i = E3i + t3i, y7r = E3r - t3r, y7i = E3i - t3i;

    const tb = n1 * 8;
    stageRe[n1] = y0r; stageIm[n1] = y0i;
    let c, s;
    c = tw200Re[tb + 1]; s = tw200Im[tb + 1]; stageRe[25 + n1]  = y1r * c - y1i * s; stageIm[25 + n1]  = y1r * s + y1i * c;
    c = tw200Re[tb + 2]; s = tw200Im[tb + 2]; stageRe[50 + n1]  = y2r * c - y2i * s; stageIm[50 + n1]  = y2r * s + y2i * c;
    c = tw200Re[tb + 3]; s = tw200Im[tb + 3]; stageRe[75 + n1]  = y3r * c - y3i * s; stageIm[75 + n1]  = y3r * s + y3i * c;
    c = tw200Re[tb + 4]; s = tw200Im[tb + 4]; stageRe[100 + n1] = y4r * c - y4i * s; stageIm[100 + n1] = y4r * s + y4i * c;
    c = tw200Re[tb + 5]; s = tw200Im[tb + 5]; stageRe[125 + n1] = y5r * c - y5i * s; stageIm[125 + n1] = y5r * s + y5i * c;
    c = tw200Re[tb + 6]; s = tw200Im[tb + 6]; stageRe[150 + n1] = y6r * c - y6i * s; stageIm[150 + n1] = y6r * s + y6i * c;
    c = tw200Re[tb + 7]; s = tw200Im[tb + 7]; stageRe[175 + n1] = y7r * c - y7i * s; stageIm[175 + n1] = y7r * s + y7i * c;
  }

  // Stage 2: 8 radix-25 FFTs, each factored as 5 x 5 radix-5 butterflies with W_25 twiddles.
  for (let k2 = 0; k2 < 8; k2++) {
    const sb = k2 * 25;
    for (let p1 = 0; p1 < 5; p1++) {
      const i0 = sb + p1;
      const a0r = stageRe[i0],      a0i = stageIm[i0];
      const a1r = stageRe[i0 + 5],  a1i = stageIm[i0 + 5];
      const a2r = stageRe[i0 + 10], a2i = stageIm[i0 + 10];
      const a3r = stageRe[i0 + 15], a3i = stageIm[i0 + 15];
      const a4r = stageRe[i0 + 20], a4i = stageIm[i0 + 20];

      const t1r = a1r + a4r, t1i = a1i + a4i, t2r = a2r + a3r, t2i = a2i + a3i;
      const t3r = a1r - a4r, t3i = a1i - a4i, t4r = a2r - a3r, t4i = a2i - a3i;
      const m1r = a0r + C5_1 * t1r + C5_2 * t2r, m1i = a0i + C5_1 * t1i + C5_2 * t2i;
      const n1r = S5_1 * t3r + S5_2 * t4r,       n1i = S5_1 * t3i + S5_2 * t4i;
      const m2r = a0r + C5_2 * t1r + C5_1 * t2r, m2i = a0i + C5_2 * t1i + C5_1 * t2i;
      const n2r = S5_2 * t3r - S5_1 * t4r,       n2i = S5_2 * t3i - S5_1 * t4i;

      const y1r = m1r + n1i, y1i = m1i - n1r, y4r = m1r - n1i, y4i = m1i + n1r;
      const y2r = m2r + n2i, y2i = m2i - n2r, y3r = m2r - n2i, y3i = m2i + n2r;

      const tb = p1 * 5;
      t25Re[p1] = a0r + t1r + t2r; t25Im[p1] = a0i + t1i + t2i;
      let c, s;
      c = tw25Re[tb + 1]; s = tw25Im[tb + 1]; t25Re[5 + p1]  = y1r * c - y1i * s; t25Im[5 + p1]  = y1r * s + y1i * c;
      c = tw25Re[tb + 2]; s = tw25Im[tb + 2]; t25Re[10 + p1] = y2r * c - y2i * s; t25Im[10 + p1] = y2r * s + y2i * c;
      c = tw25Re[tb + 3]; s = tw25Im[tb + 3]; t25Re[15 + p1] = y3r * c - y3i * s; t25Im[15 + p1] = y3r * s + y3i * c;
      c = tw25Re[tb + 4]; s = tw25Im[tb + 4]; t25Re[20 + p1] = y4r * c - y4i * s; t25Im[20 + p1] = y4r * s + y4i * c;
    }

    for (let q2 = 0; q2 < 5; q2++) {
      const i0 = q2 * 5;
      const a0r = t25Re[i0],     a0i = t25Im[i0];
      const a1r = t25Re[i0 + 1], a1i = t25Im[i0 + 1];
      const a2r = t25Re[i0 + 2], a2i = t25Im[i0 + 2];
      const a3r = t25Re[i0 + 3], a3i = t25Im[i0 + 3];
      const a4r = t25Re[i0 + 4], a4i = t25Im[i0 + 4];

      const t1r = a1r + a4r, t1i = a1i + a4i, t2r = a2r + a3r, t2i = a2i + a3i;
      const t3r = a1r - a4r, t3i = a1i - a4i, t4r = a2r - a3r, t4i = a2i - a3i;
      const m1r = a0r + C5_1 * t1r + C5_2 * t2r, m1i = a0i + C5_1 * t1i + C5_2 * t2i;
      const n1r = S5_1 * t3r + S5_2 * t4r,       n1i = S5_1 * t3i + S5_2 * t4i;
      const m2r = a0r + C5_2 * t1r + C5_1 * t2r, m2i = a0i + C5_2 * t1i + C5_1 * t2i;
      const n2r = S5_2 * t3r - S5_1 * t4r,       n2i = S5_2 * t3i - S5_1 * t4i;

      const zb = k2 + 8 * q2;
      zRe[zb]       = a0r + t1r + t2r; zIm[zb]       = a0i + t1i + t2i;
      zRe[zb + 40]  = m1r + n1i;       zIm[zb + 40]  = m1i - n1r;
      zRe[zb + 80]  = m2r + n2i;       zIm[zb + 80]  = m2i - n2r;
      zRe[zb + 120] = m2r - n2i;       zIm[zb + 120] = m2i + n2r;
      zRe[zb + 160] = m1r - n1i;       zIm[zb + 160] = m1i + n1r;
    }
  }

  // Stage 3: Unpack Hermitian-symmetric 400-point real DFT bins k = 0..200 into squared magnitudes p[k].
  const dc = zRe[0] + zIm[0], nyq = zRe[0] - zIm[0];
  p[0] = dc * dc;
  p[HALF_FFT] = nyq * nyq;
  p[100] = zRe[100] * zRe[100] + zIm[100] * zIm[100];

  for (let k = 1; k < 100; k++) {
    const mk = HALF_FFT - k;
    const ar = zRe[k], ai = zIm[k], br = zRe[mk], bi = zIm[mk];
    const er = 0.5 * (ar + br), ei = 0.5 * (ai - bi);
    const or = 0.5 * (ai + bi), oi = 0.5 * (br - ar);
    const c = tw400Re[k], s = tw400Im[k];
    const tr = or * c - oi * s, ti = or * s + oi * c;
    const xr = er + tr, xi = ei + ti;
    const yr = er - tr, yi = ei - ti;
    p[k] = xr * xr + xi * xi;
    p[mk] = yr * yr + yi * yi;
  }
}

function extractFrames(buf, frames, mean, istd) {
  const t = tables();
  const { fb, p } = t;
  const out = new Float32Array(frames * N_MELS);
  for (let f = 0; f < frames; f++) {
    fft400Power(buf, f * HOP_LENGTH, t);
    for (let m = 0; m < N_MELS; m++) {
      const { idx, w } = fb[m];
      let acc = 0;
      for (let j = 0; j < idx.length; j++) acc += p[idx[j]] * w[j];
      out[f * N_MELS + m] = (Math.log(Math.max(acc, 1e-10)) - mean[m]) * istd[m];
    }
  }
  return out;
}

/**
 * Stateful causal log-mel extractor with a 240-sample waveform history buffer.
 * Computes streaming frames incrementally without re-computing prior frames.
 */
export class StreamingLogMel {
  constructor(cmvn) {
    this.mean = Float32Array.from(cmvn.mean);
    this.istd = Float32Array.from(cmvn.std, (s) => 1.0 / Math.max(s, 1e-5));
    this.tail = new Float32Array(HISTORY_SAMPLES);
  }

  reset() {
    this.tail = new Float32Array(HISTORY_SAMPLES);
  }

  /** @param {Float32Array} pcmChunk 16 kHz mono samples -> {data: Float32Array, frames: number} */
  process(pcmChunk) {
    if (!pcmChunk || pcmChunk.length === 0) return { data: new Float32Array(0), frames: 0 };
    const buf = new Float32Array(this.tail.length + pcmChunk.length);
    buf.set(this.tail, 0);
    buf.set(pcmChunk, this.tail.length);
    const frames = buf.length >= N_FFT ? Math.floor((buf.length - N_FFT) / HOP_LENGTH) + 1 : 0;
    const consumed = frames * HOP_LENGTH;
    this.tail = buf.slice(consumed);
    if (frames === 0) return { data: new Float32Array(0), frames: 0 };
    const data = extractFrames(buf, frames, this.mean, this.istd);
    return { data, frames };
  }
}

/** @param {Float32Array} wave 16 kHz mono in [-1,1]; @param {{mean:number[],std:number[]}} cmvn  @returns {{data:Float32Array,frames:number}} */
export function logMel(wave, cmvn) {
  const mean = Float32Array.from(cmvn.mean);
  const istd = Float32Array.from(cmvn.std, (s) => 1.0 / Math.max(s, 1e-5));
  const x = new Float32Array(HISTORY_SAMPLES + wave.length);
  x.set(wave, HISTORY_SAMPLES);
  const frames = x.length >= N_FFT ? Math.floor((x.length - N_FFT) / HOP_LENGTH) + 1 : 0;
  if (frames === 0) return { data: new Float32Array(0), frames: 0 };
  const data = extractFrames(x, frames, mean, istd);
  return { data, frames };
}
