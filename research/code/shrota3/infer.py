"""Unified Shrota inference: offline + 320 ms streaming, Devanagari / Romanized / both.

    python -m shrota3.infer --wav a.wav --ckpt runs/base/best.pt --spm cache/spm512.model --cmvn cache/cmvn.json --script both
    python -m shrota3.infer --wav a.wav --onnx export/tiny/shrota3_int8.onnx ... --stream

API
    asr = ShrotaASR(ckpt=..., spm=..., cmvn=..., style="standard")      # or onnx=... for ONNX Runtime
    asr.transcribe(wave16k, script="both")      -> {"devanagari", "romanized", "pairs"}   (or a str for a single script)
    for ev in asr.stream(chunks, script="both"): ...   # chunks: iterable of float32 16 kHz arrays (any size)

Streaming = the dynamic-chunk model decoded with chunk=8 encoder frames (8 x 40 ms = 320 ms): every frame only sees
its own chunk and the past, so words finalised earlier never change.  The hypothesis is recomputed after each 320 ms
of audio (prefix re-encode; the CPU cost is a few ms for edge models) and the romaniser is applied word-by-word with
negligible overhead (see tests/test_dual_script.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shrota3.romanize import Romanizer
from shrota3.tokenizer import SpmTokenizer

SR = 16000
CHUNK_FRAMES = 8          # encoder frames per streaming chunk (40 ms each) = 320 ms
CHUNK_SAMPLES = CHUNK_FRAMES * 4 * 160   # 320 ms


def load_wave(path: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype(np.float32)


class ShrotaASR:
    def __init__(self, ckpt: str | None = None, onnx: str | None = None, spm: str = "", cmvn: str | None = None,
                 style: str = "standard", device: str = "cpu", threads: int = 1):
        import torch
        from shrota.features import LogMelExtractor
        self.torch = torch
        self.tok = SpmTokenizer(spm)
        self.fe = LogMelExtractor().to(device).eval()
        if cmvn and Path(cmvn).exists():
            st = json.load(open(cmvn))
            self.fe.set_cmvn(torch.tensor(st["mean"]), torch.tensor(st["std"]))
        self.device = device
        self.rom = {"standard": Romanizer("standard"), "casual": Romanizer("casual")}
        self.style = style
        self.model = self.sess = None
        if onnx:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            self.sess = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
        else:
            from shrota3.export import load_model
            self.model = load_model(ckpt, device, sdpa=True)

    # ---- acoustic ------------------------------------------------------------
    def logp(self, wave: np.ndarray, chunk: int = 0) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            feats = self.fe(torch.from_numpy(wave)[None].to(self.device))
            if self.sess is not None:
                return self.sess.run(None, {"feats": feats.cpu().numpy()})[0][0]
            return self.model.log_probs(feats, chunk=chunk)[0][0].cpu().numpy()

    def devanagari(self, wave: np.ndarray, chunk: int = 0) -> str:
        lp = self.logp(wave, chunk)
        return self.tok.decode(self.tok.collapse(lp.argmax(-1).tolist()))

    # ---- dual script -----------------------------------------------------------
    def render(self, deva: str, script: str = "both", style: str | None = None):
        r = self.rom[style or self.style]
        deva = " ".join(deva.split())
        if script == "devanagari":
            return deva
        words = deva.split()
        rom = [r.word(w) for w in words]
        if script == "romanized":
            return " ".join(rom)
        if script == "both":
            return {"devanagari": deva, "romanized": " ".join(rom), "pairs": list(zip(words, rom))}
        raise ValueError("script must be 'devanagari' | 'romanized' | 'both'")

    def transcribe(self, wave: np.ndarray, script: str = "both", chunk: int = 0, style: str | None = None):
        return self.render(self.devanagari(wave, chunk), script, style)

    def stream(self, chunks, script: str = "both", style: str | None = None):
        """Yield one event per completed 320 ms of audio: {t, partial, stable_words, text(script)}."""
        buf = np.zeros(0, np.float32)
        emitted = 0
        t_audio = 0.0
        for c in chunks:
            buf = np.concatenate([buf, np.asarray(c, np.float32)])
            while len(buf) - emitted * CHUNK_SAMPLES >= CHUNK_SAMPLES:
                emitted += 1
                t_audio = emitted * CHUNK_SAMPLES / SR
                deva = self.devanagari(buf[: emitted * CHUNK_SAMPLES], chunk=CHUNK_FRAMES)
                yield {"t": t_audio, "final": False, "stable_words": max(0, len(deva.split()) - 1),
                       "text": self.render(deva, script, style)}
        deva = self.devanagari(buf, chunk=CHUNK_FRAMES) if len(buf) else ""
        yield {"t": len(buf) / SR, "final": True, "stable_words": len(deva.split()), "text": self.render(deva, script, style)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--onnx")
    ap.add_argument("--spm", required=True)
    ap.add_argument("--cmvn")
    ap.add_argument("--script", default="both", choices=["devanagari", "romanized", "both"])
    ap.add_argument("--style", default="standard", choices=["standard", "casual"])
    ap.add_argument("--stream", action="store_true")
    a = ap.parse_args()
    asr = ShrotaASR(a.ckpt, a.onnx, a.spm, a.cmvn, a.style)
    w = load_wave(a.wav)
    if a.stream:
        for ev in asr.stream((w[i:i + 1600] for i in range(0, len(w), 1600)), a.script):
            print(json.dumps(ev, ensure_ascii=False))
    else:
        t0 = time.time()
        out = asr.transcribe(w, a.script)
        print(json.dumps(out, ensure_ascii=False, indent=1) if isinstance(out, dict) else out)
        print(f"# RTF {(time.time() - t0) / (len(w) / SR):.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()
