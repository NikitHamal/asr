// Shrota engine: audio -> log-mel -> ONNX (int8, WASM) -> CTC (greedy | LM beam) -> Devanagari (+ Romanized).
import * as ort from "../vendor/ort.wasm.min.mjs";
import { logMel, SAMPLE_RATE } from "./features.js";
import { W2VFbank } from "./fbank_w2v.js";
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
    s.meta = await fetch(base + "meta.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
    s.w2v = s.meta.type === "w2v-ctc";
    onStatus("Loading tokenizer…");
    s.pieces = (await fetch(base + "tokenizer.json").then((r) => r.json())).pieces; s.V = s.pieces.length;
    if (s.w2v) s.fb = new W2VFbank(await fetch(base + "fbank.json").then((r) => r.json()));
    else s.cmvn = await fetch(base + "cmvn.json").then((r) => r.json());
    const parts = s.meta.parts || ["model.int8.onnx"], bufs = [];
    let got = 0; const total = (s.meta.size_mb || 0) * 1e6;
    for (let i = 0; i < parts.length; i++) {
      const resp = await fetch(base + parts[i]); if (!resp.ok) throw new Error("missing " + parts[i]);
      const rd = resp.body.getReader(), chunks = [];
      for (;;) { const { done, value } = await rd.read(); if (done) break; chunks.push(value); got += value.length; onStatus(`Downloading acoustic model… ${(got / 1e6).toFixed(0)}${total ? " / " + (total / 1e6).toFixed(0) : ""} MB`); }
      bufs.push(...chunks);
    }
    const all = new Uint8Array(got); let o = 0; for (const c of bufs) { all.set(c, o); o += c.length; } bufs.length = 0;
    onStatus("Starting model (int8)…");
    s.session = await ort.InferenceSession.create(all, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    s.rom = { standard: new Romanizer("standard"), casual: new Romanizer("casual") };
    s.lm = null; s.lmPromise = loadLM(base + "lm.json.gz").then((lm) => { s.lm = lm; onStatus("Language model ready"); return lm; }).catch((e) => { console.warn(e); return null; });
    onStatus("Ready");
    return s;
  }

  async logp(wave) {
    let data, frames, dim = 80;
    if (this.w2v) { ({ data, frames } = this.fb.features(wave)); dim = 160; if (frames < 4) return { lp: new Float32Array(0), T: 0 }; }
    else { ({ data, frames } = logMel(wave, this.cmvn)); if (frames < 8) return { lp: new Float32Array(0), T: 0 }; }
    const out = await this.session.run({ feats: new ort.Tensor("float32", data, [1, frames, dim]) });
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
