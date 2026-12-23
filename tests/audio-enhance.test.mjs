import test from "node:test";
import assert from "node:assert/strict";
import {
  ampToDb,
  dbToGain,
  enhanceWave,
  measureSpeechLevel,
  meterPercentFromByteTimeDomain,
  StreamingWhisperAGC,
} from "../js/audio-enhance.js";

function makeTone(len, amp, freq = 320, sr = 16000) {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = amp * Math.sin((2 * Math.PI * freq * i) / sr);
  }
  return out;
}

test("enhanceWave lifts -30 dBFS whisper into healthy speech range without clipping", () => {
  const whisper = makeTone(16000, dbToGain(-30) * Math.SQRT2);
  const before = measureSpeechLevel(whisper);
  assert.ok(before.activeDb < -28 && before.activeDb > -32, `unexpected before dB: ${before.activeDb}`);

  const { pcm, gainDb, boosted } = enhanceWave(whisper, { enabled: true });
  assert.equal(boosted, true);
  assert.ok(gainDb >= 14 && gainDb <= 18, `expected ~16 dB boost, got ${gainDb}`);

  const after = measureSpeechLevel(pcm);
  assert.ok(after.activeDb >= -16 && after.activeDb <= -12, `unexpected after dB: ${after.activeDb}`);
  assert.ok(after.peak <= 0.96, `peak clipped: ${after.peak}`);
});

test("enhanceWave leaves pure silence and ultra-low room floor untouched", () => {
  const silence = makeTone(16000, dbToGain(-62) * Math.SQRT2);
  const { pcm, gainDb, boosted } = enhanceWave(silence, { enabled: true });
  assert.equal(boosted, false);
  assert.equal(gainDb, 0);
  assert.equal(pcm, silence);
});

test("enhanceWave leaves normal and loud speech untouched", () => {
  const normal = makeTone(16000, dbToGain(-12) * Math.SQRT2);
  const { pcm, gainDb, boosted } = enhanceWave(normal, { enabled: true });
  assert.equal(boosted, false);
  assert.equal(gainDb, 0);
  assert.equal(pcm, normal);
});

test("enhanceWave respects enabled=false", () => {
  const whisper = makeTone(16000, dbToGain(-32) * Math.SQRT2);
  const { pcm, boosted } = enhanceWave(whisper, { enabled: false });
  assert.equal(boosted, false);
  assert.equal(pcm, whisper);
});

test("StreamingWhisperAGC smoothly lifts whisper chunks and stays bounded on sudden loud burst", () => {
  const agc = new StreamingWhisperAGC({ enabled: true });
  const whisperChunk = makeTone(5120, dbToGain(-30) * Math.SQRT2);
  let lastDb = -180;
  for (let i = 0; i < 8; i++) {
    const out = agc.process(whisperChunk);
    lastDb = measureSpeechLevel(out).activeDb;
  }
  assert.ok(lastDb >= -19, `streaming AGC did not lift whisper enough: ${lastDb}`);

  const loudBurst = makeTone(5120, 0.9);
  const loudOut = agc.process(loudBurst);
  let maxPeak = 0;
  for (let i = 0; i < loudOut.length; i++) {
    assert.ok(Number.isFinite(loudOut[i]), "non-finite sample");
    maxPeak = Math.max(maxPeak, Math.abs(loudOut[i]));
  }
  assert.ok(maxPeak <= 0.961, `loud burst exceeded ceiling: ${maxPeak}`);
});

test("meterPercentFromByteTimeDomain makes whispers visible and silence zero", () => {
  const quiet = new Uint8Array(512);
  const amp = Math.round(dbToGain(-32) * 128);
  for (let i = 0; i < quiet.length; i++) {
    quiet[i] = 128 + (i % 2 === 0 ? amp : -amp);
  }
  const pct = meterPercentFromByteTimeDomain(quiet);
  assert.ok(pct > 30 && pct < 70, `expected whisper meter ~45%, got ${pct}`);

  const silent = new Uint8Array(512).fill(128);
  assert.equal(meterPercentFromByteTimeDomain(silent), 0);
});

test("enhanceWave evens out a loud and a quiet speaker in one recording", () => {
  const loud = makeTone(16000 * 3, dbToGain(-10) * Math.SQRT2);
  const quiet = makeTone(16000 * 3, dbToGain(-34) * Math.SQRT2);
  const wave = new Float32Array(loud.length + quiet.length);
  wave.set(loud);
  wave.set(quiet, loud.length);
  const before = wave.slice();
  const { pcm, leveled } = enhanceWave(wave);
  const db = (a, b) => ampToDb(Math.sqrt(pcm.subarray(a, b).reduce((s, x) => s + x * x, 0) / (b - a)));
  assert.equal(leveled, true);
  assert.deepEqual(wave, before);
  assert.ok(Math.abs(db(16000, 32000) - db(64000, 80000)) < 5, "both speakers end up within 5 dB");
});
