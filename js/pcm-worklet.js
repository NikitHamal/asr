// AudioWorkletProcessor that resamples microphone audio to 16 kHz mono with a 31-tap windowed-sinc
// low-pass filter (7.2 kHz cutoff) and posts transferable 320 ms (5120-sample) Float32Array chunks
// directly to the ASR Web Worker. Loudness is handled there, so the original sound is kept.
const TARGET_SR = 16000;
const CHUNK_SAMPLES = 5120; // 320 ms at 16 kHz (8 encoder frames x 4x subsample x 160 hop)
const FIR_TAPS = 31;
const FIR_HALF = (FIR_TAPS - 1) >> 1; // 15-sample group delay
const CUTOFF_HZ = 7200;

function buildLowPassKernel(sr, cutoffHz, taps) {
  const half = (taps - 1) >> 1;
  const fc = cutoffHz / sr;
  const kernel = new Float32Array(taps);
  let sum = 0;
  for (let i = 0; i < taps; i++) {
    const n = i - half;
    const sinc = n === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * n) / (Math.PI * n);
    const window = 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (taps - 1)); // Hamming
    const val = sinc * window;
    kernel[i] = val;
    sum += val;
  }
  for (let i = 0; i < taps; i++) {
    kernel[i] /= sum;
  }
  return kernel;
}

class PcmChunkProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.chunkSamples = opts.chunkSamples || CHUNK_SAMPLES;
    this.bypass = sampleRate <= TARGET_SR;
    this.ratio = sampleRate / TARGET_SR;
    this.kernel = this.bypass ? null : buildLowPassKernel(sampleRate, CUTOFF_HZ, FIR_TAPS);
    this.ring = this.bypass ? null : new Float32Array(FIR_TAPS);
    this.ringIdx = 0;
    this.seen = 0;
    this.phase = 0;
    this.prevY = 0;
    this.buf = new Float32Array(this.chunkSamples);
    this.offset = 0;
    this.workerPort = null;
    this.pending = [];
    this.stopped = false;

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (!msg) return;
      if (msg.type === "port" && msg.port) {
        this.workerPort = msg.port;
        for (const item of this.pending) {
          this.workerPort.postMessage(item, item.pcm.buffer.byteLength ? [item.pcm.buffer] : []);
        }
        this.pending.length = 0;
      } else if (msg.type === "flush") {
        if (!this.stopped) {
          this.stopped = true;
          if (!this.bypass && this.seen > 0) {
            for (let i = 0; i < FIR_HALF; i++) {
              this._pushSample(0);
            }
          }
          const tail = this.offset > 0 ? this.buf.slice(0, this.offset) : new Float32Array(0);
          this.offset = 0;
          this._post({ type: "audio-chunk", pcm: tail, finalChunk: true });
        }
        this.port.postMessage({ type: "flushed" });
      }
    };
  }

  _post(msg) {
    if (this.workerPort) {
      this.workerPort.postMessage(msg, msg.pcm.buffer.byteLength ? [msg.pcm.buffer] : []);
    } else {
      this.pending.push(msg);
    }
  }

  _emitChunk() {
    const out = this.buf;
    this.buf = new Float32Array(this.chunkSamples);
    this.offset = 0;
    this._post({ type: "audio-chunk", pcm: out, finalChunk: false });
  }

  _pushFiltered(y) {
    const ratio = this.ratio;
    let phase = this.phase;
    const prevY = this.prevY;
    while (phase <= 0) {
      const alpha = -phase;
      this.buf[this.offset++] = prevY * alpha + y * (1 - alpha);
      if (this.offset >= this.chunkSamples) {
        this._emitChunk();
      }
      phase += ratio;
    }
    this.phase = phase - 1;
    this.prevY = y;
  }

  _pushSample(x) {
    const ring = this.ring;
    ring[this.ringIdx] = x;
    this.ringIdx = this.ringIdx + 1 === FIR_TAPS ? 0 : this.ringIdx + 1;
    this.seen++;
    if (this.seen > FIR_HALF) {
      const kernel = this.kernel;
      let acc = 0;
      let idx = this.ringIdx;
      for (let k = 0; k < FIR_TAPS; k++) {
        acc += ring[idx] * kernel[k];
        idx = idx + 1 === FIR_TAPS ? 0 : idx + 1;
      }
      this._pushFiltered(acc);
    }
  }

  process(inputs) {
    if (this.stopped) return false;
    const input = inputs[0];
    if (!input || !input.length) return true;
    const ch0 = input[0];
    if (!ch0 || !ch0.length) return true;

    if (this.bypass) {
      for (let i = 0; i < ch0.length; i++) {
        this.buf[this.offset++] = ch0[i];
        if (this.offset >= this.chunkSamples) {
          this._emitChunk();
        }
      }
      return true;
    }

    for (let i = 0; i < ch0.length; i++) {
      this._pushSample(ch0[i]);
    }
    return true;
  }
}

registerProcessor("pcm-chunk-processor", PcmChunkProcessor);
