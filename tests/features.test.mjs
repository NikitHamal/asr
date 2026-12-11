// Verification & regression test for js/features.js mixed-radix 400-point real FFT.
// Compares logMel against both the original Float32 naive DFT and a Float64 naive DFT
// across all 9 clips in samples/samples.json, silence, impulses, tones, and short inputs.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  logMel,
  StreamingLogMel,
  SAMPLE_RATE,
  N_FFT as EXPORTED_N_FFT,
  HOP_LENGTH as EXPORTED_HOP_LENGTH,
  HISTORY_SAMPLES as EXPORTED_HISTORY_SAMPLES,
  N_MELS as EXPORTED_N_MELS,
} from "../js/features.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const N_FFT = 400, HOP = 160, N_MELS = 80, N_FREQ = 201, FMIN = 20.0, FMAX = 7600.0;
const hz2mel = (f) => 2595.0 * Math.log10(1.0 + f / 700.0);
const mel2hz = (m) => 700.0 * 10.0 ** (m / 2595.0) - 700.0;

function buildMelFB() {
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
  return fb;
}

function buildNaiveDFT(ArrayCtor) {
  const cos = new ArrayCtor(N_FREQ * N_FFT), sin = new ArrayCtor(N_FREQ * N_FFT);
  for (let n = 0; n < N_FFT; n++) {
    const win = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT);
    for (let k = 0; k < N_FREQ; k++) {
      const a = (2 * Math.PI * ((k * n) % N_FFT)) / N_FFT;
      cos[k * N_FFT + n] = win * Math.cos(a);
      sin[k * N_FFT + n] = -win * Math.sin(a);
    }
  }
  const fb = buildMelFB();
  return function naiveLogMel(wave, cmvn) {
    const mean = Float32Array.from(cmvn.mean), istd = Float32Array.from(cmvn.std, (s) => 1.0 / Math.max(s, 1e-5));
    const pad = N_FFT - HOP;
    const x = new Float32Array(pad + wave.length);
    x.set(wave, pad);
    const frames = x.length >= N_FFT ? Math.floor((x.length - N_FFT) / HOP) + 1 : 0;
    const out = new Float32Array(frames * N_MELS);
    const p = new ArrayCtor(N_FREQ);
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
  };
}

/** Parse a 16-bit PCM mono 16 kHz WAV file into a Float32Array in [-1, 1]. */
function readWav16k(filePath) {
  const buf = fs.readFileSync(filePath);
  assert.equal(buf.toString("ascii", 0, 4), "RIFF", `Invalid RIFF header: ${filePath}`);
  assert.equal(buf.toString("ascii", 8, 12), "WAVE", `Invalid WAVE header: ${filePath}`);
  let off = 12, channels = 1, sr = 16000, bps = 16, dataOff = -1, dataLen = 0;
  while (off + 8 <= buf.length) {
    const id = buf.toString("ascii", off, off + 4);
    const sz = buf.readUInt32LE(off + 4);
    if (id === "fmt ") {
      channels = buf.readUInt16LE(off + 10);
      sr = buf.readUInt32LE(off + 12);
      bps = buf.readUInt16LE(off + 22);
    } else if (id === "data") {
      dataOff = off + 8;
      dataLen = sz;
      break;
    }
    off += 8 + sz + (sz & 1);
  }
  assert.equal(sr, SAMPLE_RATE, `Expected 16 kHz WAV: ${filePath}`);
  assert.equal(channels, 1, `Expected mono WAV: ${filePath}`);
  assert.equal(bps, 16, `Expected 16-bit PCM WAV: ${filePath}`);
  assert.ok(dataOff >= 0, `Missing data chunk: ${filePath}`);
  const n = dataLen / 2;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = buf.readInt16LE(dataOff + i * 2) / 32768.0;
  return out;
}

function maxAbsDiff(a, b) {
  assert.equal(a.length, b.length, `Length mismatch: ${a.length} vs ${b.length}`);
  let max = 0;
  for (let i = 0; i < a.length; i++) {
    assert.ok(Number.isFinite(a[i]), `Non-finite value at index ${i}: ${a[i]}`);
    const d = Math.abs(a[i] - b[i]);
    if (d > max) max = d;
  }
  return max;
}

const naiveF32 = buildNaiveDFT(Float32Array);
const naiveF64 = buildNaiveDFT(Float64Array);
const cmvnV4 = JSON.parse(fs.readFileSync(path.join(ROOT, "model_tiny_v8/cmvn.json"), "utf8"));
const cmvnFast = JSON.parse(fs.readFileSync(path.join(ROOT, "model_tiny_v8/cmvn.json"), "utf8"));
const samplesMeta = JSON.parse(fs.readFileSync(path.join(ROOT, "samples/samples.json"), "utf8"));

function checkCase(name, wave, cmvn, expectedFrames = null) {
  const got = logMel(wave, cmvn);
  const ref32 = naiveF32(wave, cmvn);
  const ref64 = naiveF64(wave, cmvn);

  assert.equal(got.frames, ref64.frames, `${name}: frame count mismatch`);
  assert.equal(got.data.length, got.frames * N_MELS, `${name}: output length mismatch`);
  if (expectedFrames !== null) assert.equal(got.frames, expectedFrames, `${name}: expected ${expectedFrames} frames`);

  const err32 = maxAbsDiff(got.data, ref32.data);
  const err64 = maxAbsDiff(got.data, ref64.data);
  assert.ok(err32 < 1e-3, `${name}: maxAbsDiff vs Float32 DFT = ${err32} >= 1e-3`);
  assert.ok(err64 < 1e-5, `${name}: maxAbsDiff vs Float64 DFT = ${err64} >= 1e-5`);
  console.log(`PASS ${name.padEnd(32)} frames=${String(got.frames).padStart(4)}  errF32=${err32.toExponential(2)}  errF64=${err64.toExponential(2)}`);
}

// 1. All 9 clips in samples/samples.json
assert.equal(samplesMeta.samples.length, 9, "Expected 9 clips in samples/samples.json");
for (const s of samplesMeta.samples) {
  const wave = readWav16k(path.join(ROOT, s.file));
  checkCase(s.file, wave, cmvnV4);
}
// Also check Base v3 CMVN on first clip
checkCase("samples/test_fleurs_00 (v3)", readWav16k(path.join(ROOT, samplesMeta.samples[0].file)), cmvnFast);

// 2. Silence (all zeros)
checkCase("silence (1.0 s)", new Float32Array(16000), cmvnV4, 100);

// 3. Impulses (including odd/even positions & boundary positions)
for (const pos of [0, 1, 79, 159, 160, 200, 399]) {
  const imp = new Float32Array(800);
  imp[pos] = 1.0;
  checkCase(`impulse@${pos}`, imp, cmvnV4, 5);
}

// 4. Special-bin tones: DC (k=0), half-Nyquist (k=100, 4 kHz), Nyquist (k=200, 8 kHz), mixed
const dcWave = new Float32Array(640).fill(0.5);
checkCase("dc-constant", dcWave, cmvnV4, 4);

const halfNyq = Float32Array.from({ length: 640 }, (_, i) => Math.cos((Math.PI * i) / 2));
checkCase("half-nyquist (4 kHz)", halfNyq, cmvnV4, 4);

const nyq = Float32Array.from({ length: 640 }, (_, i) => (i & 1 ? -0.75 : 0.75));
checkCase("nyquist (8 kHz)", nyq, cmvnV4, 4);

// 5. Short & boundary inputs: 0, 159, 160, 400 samples
checkCase("short-0", new Float32Array(0), cmvnV4, 0);
checkCase("short-159", new Float32Array(159).fill(0.25), cmvnV4, 0);
checkCase("short-160", Float32Array.from({ length: 160 }, (_, i) => Math.sin(i * 0.1)), cmvnV4, 1);
checkCase("short-400", Float32Array.from({ length: 400 }, (_, i) => Math.sin(i * 0.07)), cmvnV4, 2);

// 6. Near-zero CMVN std clamping (must not produce NaN or Infinity)
const tinyStdCmvn = { mean: new Array(N_MELS).fill(0), std: new Array(N_MELS).fill(0) };
checkCase("zero-std-cmvn-silence", new Float32Array(320), tinyStdCmvn, 2);

// 7. Exported constants & StreamingLogMel parity with batch logMel
assert.equal(EXPORTED_N_FFT, N_FFT);
assert.equal(EXPORTED_HOP_LENGTH, HOP);
assert.equal(EXPORTED_HISTORY_SAMPLES, N_FFT - HOP);
assert.equal(EXPORTED_N_MELS, N_MELS);

{
  const wave = readWav16k(path.join(ROOT, samplesMeta.samples[0].file));
  const batch = logMel(wave, cmvnV4);
  const stream = new StreamingLogMel(cmvnV4);
  const chunks = [];
  let totalFrames = 0;
  // Irregular chunk sizes including < HOP and empty chunks
  const sizes = [0, 73, 160, 240, 512, 1024, 640, 999];
  let pos = 0, si = 0;
  while (pos < wave.length) {
    const len = sizes[si++ % sizes.length];
    const slice = wave.subarray(pos, Math.min(pos + len, wave.length));
    pos += slice.length;
    const res = stream.process(slice);
    assert.equal(res.data.length, res.frames * N_MELS);
    if (res.frames > 0) {
      chunks.push(res.data);
      totalFrames += res.frames;
    }
  }
  assert.equal(totalFrames, batch.frames, "StreamingLogMel frame count mismatch");
  const joined = new Float32Array(totalFrames * N_MELS);
  let off = 0;
  for (const c of chunks) { joined.set(c, off); off += c.length; }
  const err = maxAbsDiff(joined, batch.data);
  assert.equal(err, 0, `StreamingLogMel should match logMel bit-for-bit, got maxAbsDiff=${err}`);

  // Verify reset() restores initial 240-sample zero history
  stream.reset();
  const afterReset = stream.process(wave);
  assert.equal(afterReset.frames, batch.frames);
  assert.equal(maxAbsDiff(afterReset.data, batch.data), 0, "StreamingLogMel.reset() mismatch");
  console.log(`PASS StreamingLogMel parity           frames=${String(totalFrames).padStart(4)}  errBatch=0.00e+0`);
}

console.log("\nAll accuracy and edge-case checks passed!");
