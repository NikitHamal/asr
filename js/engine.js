// Shrota engine: audio -> log-mel -> ONNX (int8, WASM) -> CTC (greedy | LM beam) -> Devanagari (+ Romanized).
import * as ort from "../vendor/ort.wasm.min.mjs";
import { logMel, SAMPLE_RATE } from "./features.js";
import { greedy, beamSearch } from "./ctc.js";
import { loadLM } from "./lm.js";
import { Romanizer } from "./romanize.js";

ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;
ort.env.wasm.numThreads = 1; // GitHub Pages cannot send COOP/COEP => no SharedArrayBuffer threads
ort.env.wasm.proxy = false;

const MAX_SEG = 22.0; // s; the model is a full-context offline encoder, longer audio is split at the quietest point

export class Shrota {
  static async load(base = "model/", onStatus = () => {}) {
    const s = new Shrota();
    onStatus("Loading tokenizer + CMVN…");
    const [tok, cmvn] = await Promise.all([fetch(base + "tokenizer.json").then((r) => r.json()), fetch(base + "cmvn.json").then((r) => r.json())]);
    s.pieces = tok.pieces; s.V = tok.pieces.length; s.cmvn = cmvn;
    onStatus("Loading acoustic model (int8)…");
    s.session = await ort.InferenceSession.create(base + "model.int8.onnx", { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    s.rom = { standard: new Romanizer("standard"), casual: new Romanizer("casual") };
    s.lm = null; s.lmPromise = loadLM(base + "lm.json.gz").then((lm) => { s.lm = lm; onStatus("Language model ready"); return lm; }).catch((e) => { console.warn(e); return null; });
    s.meta = await fetch(base + "meta.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
    onStatus("Ready");
    return s;
  }

  async logp(wave) {
    const { data, frames } = logMel(wave, this.cmvn);
    if (frames < 8) return { lp: new Float32Array(0), T: 0 };
    const out = await this.session.run({ feats: new ort.Tensor("float32", data, [1, frames, 80]) });
    const t = out.logp;
    return { lp: t.data, T: t.dims[1] };
  }

  /** split long audio at low-energy points so each piece <= MAX_SEG seconds */
  static segments(wave) {
    const max = MAX_SEG * SAMPLE_RATE;
    if (wave.length <= max) return [[0, wave.length]];
    const segs = []; let start = 0;
    while (wave.length - start > max) {
      const lo = start + Math.floor(0.6 * max), hi = start + max, win = 3200;
      let best = hi, be = Infinity;
      for (let p = lo; p + win < hi; p += 800) {
        let e = 0; for (let i = p; i < p + win; i += 4) e += wave[i] * wave[i];
        if (e < be) { be = e; best = p + (win >> 1); }
      }
      segs.push([start, best]); start = best;
    }
    segs.push([start, wave.length]);
    return segs;
  }

  /** @returns {{devanagari:string, romanized:{standard:string,casual:string}, ms:number, audioSec:number, mode:string}} */
  async transcribe(wave, { mode = "beam", alpha = this.meta.alpha ?? 0.25, beta = this.meta.beta ?? 2.0, onProgress = () => {} } = {}) {
    const t0 = performance.now();
    if (mode === "beam" && !this.lm) await this.lmPromise;
    const useLM = mode === "beam" && this.lm;
    const parts = [], segs = Shrota.segments(wave);
    for (let i = 0; i < segs.length; i++) {
      const [a, b] = segs[i];
      const { lp, T } = await this.logp(wave.subarray(a, b));
      if (T) parts.push(useLM ? beamSearch(lp, T, this.V, this.pieces, this.lm, { alpha, beta }) : greedy(lp, T, this.V, this.pieces));
      onProgress((i + 1) / segs.length);
      await new Promise((r) => setTimeout(r, 0));
    }
    const deva = parts.join(" ").replace(/\s+/g, " ").trim();
    return { devanagari: deva, romanized: { standard: this.rom.standard.text(deva), casual: this.rom.casual.text(deva) }, ms: performance.now() - t0, audioSec: wave.length / SAMPLE_RATE, mode: useLM ? "beam+LM" : "greedy" };
  }
}

/** decode any browser-readable audio blob/ArrayBuffer to 16 kHz mono Float32Array */
export async function decodeAudio(arrayBuffer) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const buf = await ctx.decodeAudioData(arrayBuffer.slice(0));
  await ctx.close();
  const n = Math.ceil(buf.duration * SAMPLE_RATE);
  const off = new OfflineAudioContext(1, n, SAMPLE_RATE);
  const src = off.createBufferSource();
  const mono = off.createBuffer(1, buf.length, buf.sampleRate);
  const tmp = mono.getChannelData(0);
  for (let c = 0; c < buf.numberOfChannels; c++) { const d = buf.getChannelData(c); for (let i = 0; i < d.length; i++) tmp[i] += d[i] / buf.numberOfChannels; }
  src.buffer = mono; src.connect(off.destination); src.start();
  return (await off.startRendering()).getChannelData(0).slice();
}
