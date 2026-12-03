// 16 kHz, 80-bin causal log-mel (n_fft 400, hop 160, fmin 20, fmax 7600, Slaney-area-normalised triangles) + global CMVN.
// Bit-for-bit the same recipe as shrota/features.py LogMelExtractor (240-sample zero history => exactly floor(n/160) frames).
export const SAMPLE_RATE = 16000;
const N_FFT = 400, HOP = 160, N_MELS = 80, N_FREQ = 201, FMIN = 20.0, FMAX = 7600.0;
const hz2mel = (f) => 2595.0 * Math.log10(1.0 + f / 700.0);
const mel2hz = (m) => 700.0 * 10.0 ** (m / 2595.0) - 700.0;

let T = null;
function tables() {
  if (T) return T;
  const cos = new Float32Array(N_FREQ * N_FFT), sin = new Float32Array(N_FREQ * N_FFT);
  for (let n = 0; n < N_FFT; n++) {
    const win = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT); // periodic Hann
    for (let k = 0; k < N_FREQ; k++) {
      const a = (2 * Math.PI * ((k * n) % N_FFT)) / N_FFT;
      cos[k * N_FFT + n] = win * Math.cos(a);
      sin[k * N_FFT + n] = -win * Math.sin(a);
    }
  }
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
  return (T = { cos, sin, fb });
}

/** @param {Float32Array} wave 16 kHz mono in [-1,1]; @param {{mean:number[],std:number[]}} cmvn  @returns {{data:Float32Array,frames:number}} */
export function logMel(wave, cmvn) {
  const { cos, sin, fb } = tables();
  const mean = Float32Array.from(cmvn.mean), istd = Float32Array.from(cmvn.std, (s) => 1.0 / Math.max(s, 1e-5));
  const pad = N_FFT - HOP;
  const x = new Float32Array(pad + wave.length);
  x.set(wave, pad);
  const frames = x.length >= N_FFT ? Math.floor((x.length - N_FFT) / HOP) + 1 : 0;
  const out = new Float32Array(frames * N_MELS), p = new Float32Array(N_FREQ);
  for (let f = 0; f < frames; f++) {
    const off = f * HOP;
    for (let k = 0; k < N_FREQ; k++) {
      let re = 0, im = 0;
      const b = k * N_FFT;
      for (let n = 0; n < N_FFT; n++) { const s = x[off + n]; re += s * cos[b + n]; im += s * sin[b + n]; }
      p[k] = re * re + im * im;
    }
    for (let m = 0; m < N_MELS; m++) {
      const { idx, w } = fb[m];
      let acc = 0;
      for (let j = 0; j < idx.length; j++) acc += p[idx[j]] * w[j];
      out[f * N_MELS + m] = (Math.log(Math.max(acc, 1e-10)) - mean[m]) * istd[m];
    }
  }
  return { data: out, frames };
}
