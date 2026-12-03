#!/usr/bin/env python3
"""Pick unseen frozen-test clips and write /work/runs/samples.json for the dashboard:
GT | Shrota Devanagari | Shrota Romanized (standard + casual) | baseline hypothesis, plus the audio as base64 WAV.

    python scripts/make_samples.py --ckpt /work/runs/base/best.pt --baseline whisper-large-v3
"""
import argparse, base64, io, json, random, sys, wave
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from shrota3.data import ShardStore, read_manifest
from shrota3.infer import ShrotaASR

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--cache", default="/work/shrota3/cache")
ap.add_argument("--baseline", default="whisper-large-v3", help="comma-separated list, e.g. mms-1b-all,whisper-small")
ap.add_argument("--out", default="/work/runs/samples.json")
ap.add_argument("--n", type=int, default=3)
a = ap.parse_args()
asr = ShrotaASR(ckpt=a.ckpt, spm=f"{a.cache}/spm512.model", cmvn=f"{a.cache}/cmvn.json")
rows = read_manifest(f"{a.cache}/manifest.jsonl")
store = ShardStore(a.cache)
rng = random.Random(7)
out = []
for sp in ("test_fleurs", "test_slr54", "test_cv17"):
    names = [b for b in a.baseline.split(",") if b]
    bases = {}
    for nm in names:
        bases[nm] = {}
        try:
            for l in open(f"/work/runs/baselines/{nm}_{sp}.jsonl", encoding="utf-8"):
                d = json.loads(l); bases[nm][d["id"]] = d["hyp"]
        except Exception:
            pass
    cand = [r for r in rows if r["split"] == sp and 3.0 <= r["dur"] <= 9.0]
    for r in rng.sample(cand, min(a.n, len(cand))):
        pcm = store.wave(r["shard"], r["off"], r["n"])
        w = pcm.astype(np.float32) / 32768.0
        deva = asr.devanagari(w)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000); f.writeframes(pcm.tobytes())
        out.append({"split": sp, "id": r["id"], "ref": r["text"], "deva": deva, "roman": asr.render(deva, "romanized", "standard"),
                    "roman_casual": asr.render(deva, "romanized", "casual"), "baseline": bases[names[0]].get(r["id"], ""),
                    "baseline_name": names[0],
                    "baselines": {nm: bases[nm].get(r["id"], "") for nm in names}, "wav_b64": base64.b64encode(buf.getvalue()).decode()})
json.dump(out, open(a.out, "w"), ensure_ascii=False)
print("wrote", a.out, len(out))
