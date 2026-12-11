// AudioWorkletProcessor that resamples microphone audio to 16 kHz mono and posts
// transferable 320 ms (5120-sample) Float32Array chunks directly to the ASR Web Worker.
const TARGET_SR = 16000;
const CHUNK_SAMPLES = 5120; // 320 ms at 16 kHz (8 encoder frames x 4x subsample x 160 hop)

class PcmChunkProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.chunkSamples = opts.chunkSamples || CHUNK_SAMPLES;
    this.ratio = sampleRate / TARGET_SR;
    this.pos = 0;
    this.acc = 0;
    this.count = 0;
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
        this.stopped = true;
        const tail = this.offset > 0 ? this.buf.slice(0, this.offset) : new Float32Array(0);
        this.offset = 0;
        this._post({ type: "audio-chunk", pcm: tail, finalChunk: true });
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

  process(inputs) {
    if (this.stopped) return false;
    const input = inputs[0];
    if (!input || !input.length) return true;
    const ch0 = input[0];
    if (!ch0 || !ch0.length) return true;

    const ratio = this.ratio;
    let pos = this.pos;
    let acc = this.acc;
    let count = this.count;

    for (let i = 0; i < ch0.length; i++) {
      acc += ch0[i];
      count++;
      pos += 1;
      if (pos >= ratio) {
        this.buf[this.offset++] = acc / count;
        acc = 0;
        count = 0;
        pos -= ratio;
        if (this.offset >= this.chunkSamples) {
          this._emitChunk();
        }
      }
    }

    this.pos = pos;
    this.acc = acc;
    this.count = count;
    return true;
  }
}

registerProcessor("pcm-chunk-processor", PcmChunkProcessor);
