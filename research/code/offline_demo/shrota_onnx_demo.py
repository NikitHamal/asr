#!/usr/bin/env python3
"""Standalone offline demo: WAV -> Shrota v3 INT8 ONNX -> greedy CTC -> Devanagari + Romanized Nepali.

Needs only numpy + onnxruntime (no torch, no sentencepiece, no internet).  Mirrors the browser engine
(`asr/js/features.js`, `engine.js`) and `shrota3/infer.py`.

    python3 shrota_onnx_demo.py --model model.int8.onnx --tokenizer tokenizer.json --cmvn cmvn.json \
            --wav test_fleurs_00.wav [--wav ...] [--ref-json samples.json] [--style casual]

WAV: 16 kHz mono 16-bit PCM (what the shipped samples use).  Audio longer than ~22 s should be split first
(the model is a full-context offline encoder; the site splits at the quietest point).
`--ref-json` (samples.json with {"samples":[{"file","ref"}]}) additionally prints strict WER per clip.
"""
import argparse, json, re, sys, time, unicodedata, wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                     # research/code  (romanize.py is torch-free but sits in a package)

SR, N_FFT, HOP, N_MELS, FMIN, FMAX = 16000, 400, 160, 80, 20.0, 7600.0


def _mel_fb():
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)
    fft = np.linspace(0.0, SR / 2.0, N_FFT // 2 + 1)
    hz = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2))
    fb = np.zeros((N_MELS, len(fft)), np.float32)
    for i in range(N_MELS):
        l, c, r = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((fft - l) / max(c - l, 1e-8), (r - fft) / max(r - c, 1e-8)))
    fb *= (2.0 / np.maximum(hz[2:N_MELS + 2] - hz[:N_MELS], 1e-8))[:, None]       # Slaney area norm
    return fb


FB = _mel_fb()
WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)  # periodic Hann


def log_mel(wave_f32, cmvn):
    x = np.concatenate([np.zeros(N_FFT - HOP, np.float32), wave_f32])               # causal left pad 240
    n = (len(x) - N_FFT) // HOP + 1
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.fft.rfft(x[idx] * WIN, n=N_FFT, axis=-1)
    mel = (spec.real ** 2 + spec.imag ** 2) @ FB.T
    lm = np.log(np.maximum(mel, 1e-10))
    mean = np.asarray(cmvn["mean"], np.float32)
    istd = 1.0 / np.maximum(np.asarray(cmvn["std"], np.float32), 1e-5)
    return ((lm - mean) * istd).astype(np.float32)


def read_wav(p):
    with wave.open(str(p), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16 kHz mono 16-bit PCM"
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def greedy(logp, pieces, blank=0):
    ids, prev = [], -1
    for i in logp.argmax(-1).tolist():
        if i != prev and i != blank:
            ids.append(i)
        prev = i
    return " ".join("".join(pieces[i] for i in ids).replace("\u2581", " ").split())


_ZW = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_DG = str.maketrans("0123456789", "\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f")


def norm(t):                                            # == shrota3/text.py::normalize_asr
    t = unicodedata.normalize("NFC", t).translate(_ZW).lower().translate(_DG)
    t = re.sub(r"[\u0964\u0965\u0970]", " ", t)
    return re.sub(r"\s+", " ", re.sub(r"[^\u0900-\u097f a-z]", " ", t)).strip()


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--cmvn", required=True)
    ap.add_argument("--wav", action="append", required=True); ap.add_argument("--ref-json")
    ap.add_argument("--style", default="standard", choices=["standard", "casual"])
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    pieces = json.load(open(a.tokenizer))["pieces"]; cmvn = json.load(open(a.cmvn))
    try:
        from shrota3.romanize import Romanizer; rom = Romanizer(a.style)
    except Exception as e:                              # romanizer is optional for the acoustic demo
        rom = None; print("# romanizer unavailable:", e, file=sys.stderr)
    refs = {}
    if a.ref_json:
        refs = {Path(s["file"]).name: s["ref"] for s in json.load(open(a.ref_json))["samples"]}
    errs = tot = 0
    for p in a.wav:
        w = read_wav(p); t0 = time.time()
        lp = sess.run(None, {"feats": log_mel(w, cmvn)[None]})[0][0]        # [T/4, 512] log-probs, 40 ms/frame
        deva = greedy(lp, pieces); dt = time.time() - t0
        print(f"{Path(p).name}  ({len(w)/SR:.1f}s, RTF {dt/(len(w)/SR):.3f})")
        print("  deva:", deva)
        if rom: print("  roman:", " ".join(rom.word(x) for x in deva.split()))
        r = refs.get(Path(p).name)
        if r:
            R, H = norm(r).split(), norm(deva).split(); e = edit(R, H); errs += e; tot += len(R)
            print(f"  ref :  {norm(r)}\n  WER {100*e/max(1,len(R)):.1f}%")
    if tot: print(f"TOTAL strict WER over {len(a.wav)} clips: {100*errs/tot:.2f}%  (12 clips = a smoke test, NOT a benchmark)")


if __name__ == "__main__":
    main()
