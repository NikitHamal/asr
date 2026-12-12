// Whisper-safe audio front-end for quiet speech & soft whispers.
// Lifts low-volume speech toward a healthy speech RMS while guarding room-noise silence
// and applying a transparent soft-knee limiter so normal/loud speech never clips.

const EPS = 1e-9;
const FRAME_SAMPLES = 320; // 20 ms at 16 kHz

/** Convert linear amplitude / RMS to dBFS. */
export function ampToDb(v) {
  return 20 * Math.log10(Math.max(v, EPS));
}

/** Convert dB to linear gain multiplier. */
export function dbToGain(db) {
  return Math.pow(10, db / 20);
}

/** Transparent soft-knee limiter that preserves [-0.85, 0.85] linearly and smoothly bounds peaks below ceiling. */
export function softLimit(x, ceiling = 0.96) {
  const knee = 0.85;
  const ax = Math.abs(x);
  if (ax <= knee) return x;
  const span = ceiling - knee;
  const excess = (ax - knee) / span;
  const shaped = knee + span * Math.tanh(excess);
  return x < 0 ? -shaped : shaped;
}

/**
 * Compute active-speech RMS across 20 ms frames (75th-percentile of frames above noise floor).
 * Returns { activeRms, activeDb, peak, activeFrames }.
 */
export function measureSpeechLevel(pcm, noiseFloorDb = -50) {
  if (!pcm || pcm.length === 0) {
    return { activeRms: 0, activeDb: -180, peak: 0, activeFrames: 0 };
  }
  const noiseFloorRms = dbToGain(noiseFloorDb);
  const frameRms = [];
  let peak = 0;

  for (let i = 0; i < pcm.length; i += FRAME_SAMPLES) {
    const end = Math.min(i + FRAME_SAMPLES, pcm.length);
    let sumSq = 0;
    for (let j = i; j < end; j++) {
      const s = pcm[j];
      const a = Math.abs(s);
      if (a > peak) peak = a;
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / (end - i));
    if (rms >= noiseFloorRms) frameRms.push(rms);
  }

  if (frameRms.length === 0) {
    return { activeRms: 0, activeDb: -180, peak, activeFrames: 0 };
  }
  frameRms.sort((a, b) => a - b);
  const idx = Math.min(frameRms.length - 1, Math.floor(frameRms.length * 0.75));
  const activeRms = frameRms[idx];
  return {
    activeRms,
    activeDb: ampToDb(activeRms),
    peak,
    activeFrames: frameRms.length,
  };
}

/**
 * Clip-level whisper-safe leveler for recorded or uploaded 16 kHz mono Float32Array audio.
 * Does not mutate the input buffer.
 */
export function enhanceWave(
  pcm,
  {
    enabled = true,
    targetDb = -14,
    noiseFloorDb = -50,
    maxBoostDb = 22,
    minTriggerDb = -17,
    ceiling = 0.96,
  } = {},
) {
  if (!enabled || !pcm || pcm.length === 0) {
    return { pcm, gainDb: 0, boosted: false };
  }
  const { activeDb, activeFrames } = measureSpeechLevel(pcm, noiseFloorDb);
  if (activeFrames === 0 || activeDb >= minTriggerDb) {
    return { pcm, gainDb: 0, boosted: false };
  }

  const gainDb = Math.max(0, Math.min(maxBoostDb, targetDb - activeDb));
  if (gainDb < 0.75) {
    return { pcm, gainDb: 0, boosted: false };
  }

  const gain = dbToGain(gainDb);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    out[i] = softLimit(pcm[i] * gain, ceiling);
  }
  return { pcm: out, gainDb: Number(gainDb.toFixed(1)), boosted: true };
}

/**
 * Stateful streaming soft-knee AGC for live 16 kHz microphone chunks.
 * Gently lifts whispers & quiet speech while holding steady during room silence.
 */
export class StreamingWhisperAGC {
  constructor({
    enabled = true,
    targetDb = -14,
    noiseFloorDb = -50,
    maxBoostDb = 22,
    attack = 0.45,
    release = 0.14,
    ceiling = 0.96,
  } = {}) {
    this.enabled = enabled;
    this.targetRms = dbToGain(targetDb);
    this.noiseFloorRms = dbToGain(noiseFloorDb);
    this.maxGain = dbToGain(maxBoostDb);
    this.attack = attack;
    this.release = release;
    this.ceiling = ceiling;
    this.gain = 1.0;
  }

  reset() {
    this.gain = 1.0;
  }

  /** Process a Float32Array chunk in-place or returning a new buffer. */
  process(chunk, { inPlace = false } = {}) {
    if (!this.enabled || !chunk || chunk.length === 0) return chunk;

    let sumSq = 0;
    for (let i = 0; i < chunk.length; i++) {
      const s = chunk[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / chunk.length);

    let desiredGain = this.gain;
    if (rms >= this.noiseFloorRms) {
      desiredGain = Math.min(this.maxGain, Math.max(1.0, this.targetRms / Math.max(rms, EPS)));
    } else {
      // Gently relax toward neutral gain during pure silence so room floor isn't pumped.
      desiredGain = Math.max(1.0, this.gain * 0.92);
    }

    const coeff = desiredGain < this.gain ? this.attack : this.release;
    const prevGain = this.gain;
    const nextGain = prevGain + coeff * (desiredGain - prevGain);
    this.gain = nextGain;

    const out = inPlace ? chunk : new Float32Array(chunk.length);
    const invN = chunk.length > 1 ? 1 / (chunk.length - 1) : 0;
    for (let i = 0; i < chunk.length; i++) {
      // Linearly ramp gain across the chunk to prevent step clicks at chunk edges.
      const g = prevGain + (nextGain - prevGain) * (i * invN);
      out[i] = softLimit(chunk[i] * g, this.ceiling);
    }
    return out;
  }
}

/**
 * Logarithmic dB-scaled meter percentage (0..100) from unsigned 8-bit AnalyserNode time-domain data.
 * Makes soft whispers (-42..-24 dBFS) clearly visible instead of flatlining.
 */
export function meterPercentFromByteTimeDomain(buf, minDb = -54, maxDb = -6) {
  if (!buf || buf.length === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < buf.length; i++) {
    const x = (buf[i] - 128) / 128;
    sumSq += x * x;
  }
  const rms = Math.sqrt(sumSq / buf.length);
  const db = ampToDb(rms);
  const pct = ((db - minDb) / (maxDb - minDb)) * 100;
  return Math.max(0, Math.min(100, pct));
}
