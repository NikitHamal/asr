import { Shrota, decodeAudio } from "./engine.js";
import { wer } from "./ctc.js";

const $ = (s, r = document) => r.querySelector(s);
const state = { asr: null, mode: "beam", style: "standard", last: null, recording: null };

const toast = (m) => { const t = $("#toast"); t.textContent = m; t.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("show"), 2600); };
const pill = (t, ok) => { const p = $("#modelPill"); p.textContent = t; p.classList.toggle("ok", !!ok); };

function showResult(r, url) {
  state.last = r;
  $("#result").hidden = false;
  $("#deva").textContent = r.devanagari || "—";
  renderRom();
  $("#stats").innerHTML = `<span>${r.audioSec.toFixed(1)} s audio</span><span>${(r.ms / 1000).toFixed(2)} s compute</span><span>RTF ${(r.ms / 1000 / Math.max(r.audioSec, 0.01)).toFixed(3)}</span><span>${r.mode}</span>`;
  const p = $("#player");
  if (url) { p.src = url; p.hidden = false; }
}
function renderRom() { if (state.last) $("#rom").textContent = state.last.romanized[state.style] || "—"; }

async function run(wave, url) {
  if (!state.asr) return toast("Model still loading…");
  pill("transcribing…");
  try {
    const r = await state.asr.transcribe(wave, { mode: state.mode });
    showResult(r, url);
  } catch (e) { console.error(e); toast("Error: " + e.message); }
  pill(state.asr.meta.label || "ready", true);
}

async function fromFile(f) {
  try { toast("Decoding audio…"); const buf = await f.arrayBuffer(); const wave = await decodeAudio(buf); await run(wave, URL.createObjectURL(f)); }
  catch (e) { console.error(e); toast("Could not decode that file"); }
}

// ---- recording (live transcript while speaking, full beam+LM pass on stop) ----------------------------------------------
function toWav(samples, sr = 16000) {
  const buf = new ArrayBuffer(44 + samples.length * 2), v = new DataView(buf);
  const w = (o, t) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  return new Blob([buf], { type: "audio/wav" });
}
/** box-filter downsample a native-rate chunk to 16 kHz (carry keeps the fractional position between chunks) */
function makeResampler(inRate) {
  const ratio = inRate / 16000; let pos = 0, acc = 0, n = 0;
  return (chunk) => {
    const out = [];
    for (let i = 0; i < chunk.length; i++) {
      acc += chunk[i]; n++; pos += 1;
      if (pos >= ratio) { out.push(acc / n); acc = 0; n = 0; pos -= ratio; }
    }
    return out;
  };
}
async function toggleRec() {
  const btn = $("#recBtn");
  if (state.recording) { state.recording.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
    const ac = new (window.AudioContext || window.webkitAudioContext)();
    await ac.resume();
    const src = ac.createMediaStreamSource(stream), an = ac.createAnalyser(); an.fftSize = 512; src.connect(an);
    const sp = ac.createScriptProcessor(4096, 1, 1), mute = ac.createGain(); mute.gain.value = 0;
    src.connect(sp); sp.connect(mute); mute.connect(ac.destination);
    const resample = makeResampler(ac.sampleRate), pcm = [];
    sp.onaudioprocess = (e) => { const r = resample(e.inputBuffer.getChannelData(0)); for (let i = 0; i < r.length; i++) pcm.push(r[i]); };
    const lv = new Uint8Array(an.fftSize); let raf;
    const tick = () => { an.getByteTimeDomainData(lv); let m = 0; for (const v of lv) m = Math.max(m, Math.abs(v - 128)); $("#level i").style.width = Math.min(100, m * 1.6) + "%"; raf = requestAnimationFrame(tick); };
    tick();
    let busy = false, alive = true;
    const live = async () => {
      if (!alive || busy || pcm.length < 16000 * 0.8) return;
      busy = true;
      try {
        const win = Float32Array.from(pcm.slice(Math.max(0, pcm.length - 16000 * (state.asr.w2v ? 8 : 14))));   // live preview: last 8-14 s, greedy
        const r = await state.asr.transcribe(win, { mode: "greedy" });
        if (alive) { $("#result").hidden = false; state.last = r; $("#deva").textContent = r.devanagari || "…"; renderRom(); $("#stats").innerHTML = `<span>● live preview</span><span>${(pcm.length / 16000).toFixed(1)} s</span>`; }
      } catch (e) { console.warn(e); }
      busy = false;
    };
    const timer = setInterval(live, 900);
    state.recording = {
      stop: async () => {
        alive = false; clearInterval(timer); cancelAnimationFrame(raf); sp.disconnect(); src.disconnect(); ac.close(); stream.getTracks().forEach((t) => t.stop());
        state.recording = null; btn.classList.remove("rec"); $("#recLabel").textContent = "Record"; $("#level i").style.width = "0";
        while (busy) await new Promise((r) => setTimeout(r, 30));
        const wave = Float32Array.from(pcm);
        if (wave.length < 16000 * 0.4) return toast("Recording too short");
        await run(wave, URL.createObjectURL(toWav(wave)));
      },
    };
    btn.classList.add("rec"); $("#recLabel").textContent = "Stop";
  } catch (e) { toast("Microphone unavailable: " + e.message); }
}

// ---- samples ------------------------------------------------------------------------------------------------------------
const SPLIT = { test_fleurs: "FLEURS", test_slr54: "OpenSLR-54", test_cv17: "Common Voice 17", test_iv: "IndicVoices" };
async function loadSamples() {
  const j = await fetch("samples/samples.json").then((r) => r.json()).catch(() => null);
  if (!j) return;
  $("#sampleNote").textContent = `${j.samples.length} clips`;
  const box = $("#samples");
  for (const s of j.samples) {
    const el = document.createElement("div"); el.className = "sample";
    el.innerHTML = `<div class="row between"><span class="tag">${SPLIT[s.split] || s.split}</span><span class="muted small">${s.dur}s</span></div>
      <audio controls preload="none" src="${s.file}"></audio>
      <div class="kv"><b>Reference</b><span class="deva">${s.ref}</span></div>
      <div class="out"></div>
      <button class="btn small">Transcribe live</button>`;
    el.querySelector("button").onclick = async (e) => {
      if (!state.asr) return toast("Model still loading…");
      e.target.disabled = true; e.target.textContent = "Running…";
      const buf = await fetch(s.file).then((r) => r.arrayBuffer());
      const wave = await decodeAudio(buf);
      const r = await state.asr.transcribe(wave, { mode: state.mode });
      const w = wer(s.ref, r.devanagari);
      el.querySelector(".out").innerHTML = `<div class="kv"><b>Shrota <i class="m">${r.mode}</i></b><span class="deva">${r.devanagari}</span></div>
        <div class="kv"><b>Romanized</b><span class="rom">${r.romanized[state.style]}</span></div>
        <div class="kv"><b>WER</b><span class="${w < 20 ? "good" : w < 50 ? "mid" : "bad"}">${w.toFixed(1)}%</span><span class="muted small"> · ${(r.ms / 1000).toFixed(2)}s</span></div>`;
      e.target.disabled = false; e.target.textContent = "Run again";
    };
    box.appendChild(el);
  }
}

// ---- wire up ------------------------------------------------------------------------------------------------------------------
$("#recBtn").onclick = toggleRec;
$("#file").onchange = (e) => e.target.files[0] && fromFile(e.target.files[0]);
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => document.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => document.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
document.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) fromFile(f); });
document.querySelectorAll(".seg button[data-mode]").forEach((b) => (b.onclick = () => { state.mode = b.dataset.mode; document.querySelectorAll(".seg button[data-mode]").forEach((x) => x.classList.toggle("on", x === b)); }));
document.querySelectorAll("#styleSeg button").forEach((b) => (b.onclick = () => { state.style = b.dataset.style; document.querySelectorAll("#styleSeg button").forEach((x) => x.classList.toggle("on", x === b)); renderRom(); }));
document.querySelectorAll(".copy").forEach((b) => (b.onclick = () => { const t = $(b.dataset.copy === "deva" ? "#deva" : "#rom").textContent; navigator.clipboard.writeText(t).then(() => toast("Copied")); }));

// ---- model tiers + benchmark -----------------------------------------------------------------------------------------------
async function loadTier(dir) {
  state.asr = null; $("#recBtn").disabled = true; pill("loading…");
  document.querySelectorAll("#tierSeg button").forEach((x) => x.classList.toggle("on", x.dataset.tier === dir));
  try {
    state.asr = await Shrota.load(dir + "/", (m) => pill(m));
    const m = state.asr.meta;
    $("#modelName").textContent = m.label || "Shrota";
    $("#foot").textContent = m.build || "";
    pill(m.label || "ready", true);
    $("#recBtn").disabled = false;
  } catch (e) { console.error(e); pill("model failed to load"); toast("Model load failed: " + e.message); }
}
document.querySelectorAll("#tierSeg button").forEach((b) => (b.onclick = () => { if (!b.classList.contains("on") || !state.asr) loadTier(b.dataset.tier); }));

async function loadBench() {
  const j = await fetch("model/bench.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!j) return;
  const sets = [["test_slr54", "OpenSLR-54"], ["test_fleurs", "FLEURS"], ["test_cv17", "Common Voice 17"], ["test_iv", "IndicVoices (conversational)"]];
  const best = Object.fromEntries(sets.map(([k]) => [k, Math.min(...j.rows.map((r) => (r.res[k] ? r.res[k][0] : 1e9)))]));
  $("#bench").innerHTML = `<tr><th>System</th><th>Size</th>${sets.map(([, n]) => `<th>${n}<br><small>WER / CER %</small></th>`).join("")}</tr>` + j.rows.map((r) =>
    `<tr class="${r.mine ? "mine" : ""}"><td>${r.name}${r.note ? `<br><small class="muted">${r.note}</small>` : ""}</td><td>${r.size || ""}</td>` +
    sets.map(([k]) => { const v = r.res[k]; return v ? `<td class="${v[0] === best[k] ? "best" : ""}">${v[0].toFixed(1)} <small>/ ${v[1].toFixed(1)}</small></td>` : "<td>—</td>"; }).join("") + "</tr>").join("");
  $("#benchNote").textContent = j.footnote || "";
  $("#benchCard").hidden = false;
}
loadSamples(); loadBench();
fetch("tiers.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({})).then((t) => loadTier(t.default || "model"));
