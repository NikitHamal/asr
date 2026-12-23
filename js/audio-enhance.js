// Loudness front-end for speech recorded too quietly or at uneven levels.
// Recordings that mix loud and quiet speakers are leveled window by window; evenly quiet ones get
// one gain for the whole clip. Room noise is never lifted and a soft-knee limiter prevents clipping.

const EPS = 1e-9;
const SAMPLE_RATE = 16000;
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

/** Compute percentile p (0..1) on a pre-sorted numeric array with linear interpolation. */
function percentileSorted(sorted, p) {
  const n = sorted.length;
  if (n === 0) return -180;
  if (n === 1) return sorted[0];
  const pos = Math.max(0, Math.min(1, p)) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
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
 * Speech-gated short-window dynamic-range leveler for 16 kHz mono Float32Array audio.
 * Uses 1.5 s analysis windows, 0.5 s hops, a -48 dBFS noise-floor gate, and a 6 dB
 * (p90 - p10) active-speech spread trigger. Applies forward-backward smoothed bidirectional
 * gain ([-6 dB, +24 dB]) followed by softLimit so peaks stay below ceiling.
 */
function levelDynamics(
  pcm,
  {
    sampleRate = SAMPLE_RATE,
    targetDb = -16,
    noiseFloorDb = -48,
    windowSec = 1.5,
    hopSec = 0.5,
    spreadTriggerDb = 6.0,
    minGainDb = -6.0,
    maxBoostDb = 24.0,
    smoothAlpha = 0.55,
    ceiling = 0.96,
  } = {},
) {
  const frameSamples = Math.max(1, Math.round(sampleRate * 0.02));
  const nFrames = Math.ceil(pcm.length / frameSamples);
  const frameRms = new Float32Array(nFrames);
  const noiseFloorRms = dbToGain(noiseFloorDb);

  let activeFrameCount = 0;
  for (let f = 0; f < nFrames; f++) {
    const start = f * frameSamples;
    const end = Math.min(start + frameSamples, pcm.length);
    let sumSq = 0;
    for (let i = start; i < end; i++) {
      const s = pcm[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / (end - start));
    frameRms[f] = rms;
    if (rms >= noiseFloorRms) activeFrameCount++;
  }

  if (activeFrameCount === 0) {
    return { pcm, gainDb: 0, boosted: false, leveled: false, spreadDb: 0 };
  }

  const winFrames = Math.max(1, Math.round(windowSec / 0.02));
  const hopFrames = Math.max(1, Math.round(hopSec / 0.02));
  const minActiveFramesPerWin = Math.max(1, Math.min(3, Math.ceil(winFrames * 0.04)));

  const winCenters = [];
  const winActiveDb = [];
  const winIsActive = [];
  const activeDbSamples = [];

  for (let startF = 0; startF < nFrames; startF += hopFrames) {
    const endF = Math.min(startF + winFrames, nFrames);
    if (startF > 0 && endF - startF < Math.floor(hopFrames * 0.5)) break;

    let sumActiveSq = 0;
    let countActive = 0;
    for (let f = startF; f < endF; f++) {
      const r = frameRms[f];
      if (r >= noiseFloorRms) {
        sumActiveSq += r * r;
        countActive++;
      }
    }

    const centerSample = Math.min(
      pcm.length - 1,
      Math.floor(((startF + endF) * 0.5) * frameSamples),
    );
    winCenters.push(centerSample);

    if (countActive >= minActiveFramesPerWin) {
      const db = ampToDb(Math.sqrt(sumActiveSq / countActive));
      winActiveDb.push(db);
      winIsActive.push(true);
      activeDbSamples.push(db);
    } else {
      winActiveDb.push(-180);
      winIsActive.push(false);
    }

    if (endF >= nFrames) break;
  }

  if (activeDbSamples.length < 2) {
    return { pcm, gainDb: 0, boosted: false, leveled: false, spreadDb: 0 };
  }

  const sortedDb = activeDbSamples.slice().sort((a, b) => a - b);
  const p10 = percentileSorted(sortedDb, 0.1);
  const p90 = percentileSorted(sortedDb, 0.9);
  const spreadDb = p90 - p10;

  if (spreadDb < spreadTriggerDb) {
    return {
      pcm,
      gainDb: 0,
      boosted: false,
      leveled: false,
      spreadDb: Number(spreadDb.toFixed(1)),
    };
  }

  // Target raw bidirectional gain per hop window; silent windows stay at 0 dB (never amplify noise).
  const nWin = winCenters.length;
  const rawGainDb = new Float32Array(nWin);
  for (let w = 0; w < nWin; w++) {
    if (winIsActive[w]) {
      const desired = targetDb - winActiveDb[w];
      rawGainDb[w] = Math.max(minGainDb, Math.min(maxBoostDb, desired));
    } else {
      rawGainDb[w] = 0;
    }
  }

  // Zero-phase forward-backward exponential smoothing across hop windows.
  const fwd = new Float32Array(nWin);
  fwd[0] = rawGainDb[0];
  for (let w = 1; w < nWin; w++) {
    fwd[w] = smoothAlpha * rawGainDb[w] + (1 - smoothAlpha) * fwd[w - 1];
  }
  const smoothedDb = new Float32Array(nWin);
  smoothedDb[nWin - 1] = fwd[nWin - 1];
  for (let w = nWin - 2; w >= 0; w--) {
    smoothedDb[w] = smoothAlpha * fwd[w] + (1 - smoothAlpha) * smoothedDb[w + 1];
  }

  // Convert smoothed window gains to linear scale and interpolate per sample.
  const winGains = new Float32Array(nWin);
  let maxAbsGainDb = 0;
  let peakGainDb = 0;
  for (let w = 0; w < nWin; w++) {
    winGains[w] = dbToGain(smoothedDb[w]);
    if (Math.abs(smoothedDb[w]) > maxAbsGainDb) {
      maxAbsGainDb = Math.abs(smoothedDb[w]);
      peakGainDb = smoothedDb[w];
    }
  }

  const out = new Float32Array(pcm.length);
  const firstCenter = winCenters[0];
  const firstGain = winGains[0];
  for (let i = 0; i < firstCenter; i++) {
    out[i] = softLimit(pcm[i] * firstGain, ceiling);
  }

  for (let w = 0; w < nWin - 1; w++) {
    const c0 = winCenters[w];
    const c1 = winCenters[w + 1];
    const g0 = winGains[w];
    const g1 = winGains[w + 1];
    const span = c1 - c0;
    const invSpan = span > 0 ? 1 / span : 0;
    for (let i = c0; i < c1; i++) {
      const g = g0 + (g1 - g0) * ((i - c0) * invSpan);
      out[i] = softLimit(pcm[i] * g, ceiling);
    }
  }

  const lastCenter = winCenters[nWin - 1];
  const lastGain = winGains[nWin - 1];
  for (let i = lastCenter; i < pcm.length; i++) {
    out[i] = softLimit(pcm[i] * lastGain, ceiling);
  }

  return {
    pcm: out,
    gainDb: Number(peakGainDb.toFixed(1)),
    boosted: peakGainDb > 0.5,
    leveled: true,
    spreadDb: Number(spreadDb.toFixed(1)),
  };
}

/** One gain for a whole clip whose speech is evenly quiet. */
function boostQuietClip(
  pcm,
  {
    targetDb = -14,
    noiseFloorDb = -50,
    maxBoostDb = 22,
    minTriggerDb = -17,
    ceiling = 0.96,
  } = {},
) {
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
 * Even out the loudness of recorded or uploaded 16 kHz mono Float32Array audio before transcription.
 * Does not mutate the input buffer.
 */
export function enhanceWave(pcm, { enabled = true, sampleRate = SAMPLE_RATE } = {}) {
  if (!enabled || !pcm || pcm.length === 0) {
    return { pcm, gainDb: 0, boosted: false, leveled: false, spreadDb: 0 };
  }
  const leveled = levelDynamics(pcm, { sampleRate });
  if (leveled.leveled) return leveled;
  return { ...boostQuietClip(pcm), leveled: false, spreadDb: leveled.spreadDb };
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
