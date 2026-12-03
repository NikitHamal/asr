#!/usr/bin/env python3
"""Fair, apples-to-apples baselines on the FROZEN v3 test sets (test_slr54 / test_fleurs / test_cv17).

Fixes the POSTMORTEM #4 trap (Whisper scored 244 % WER because of hallucination loops / no language forcing / no shared
normalisation).  Here every system:
  * sees exactly the same clips (manifest splits ``test_*``, never in any training split),
  * is scored with the same ``shrota3.metrics.score`` (same ``normalize_asr`` on refs and hyps; strict + lenient WER, CER),
  * is decoded greedily, Whisper with the language forced to Nepali, task=transcribe, no timestamps, a *duration-proportional*
    ``max_new_tokens`` cap and a loop guard (a word repeated > 3x in a row is collapsed).  Raw (unguarded) WER is reported too.

    python scripts/bench_fair_v3.py --models whisper-small whisper-large-v3 mms-1b-all --out /work/runs/baselines
"""
from __future__ import annotations
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from shrota3 import metrics
from shrota3.data import ShardStore, read_manifest

SPLITS = ("test_slr54", "test_fleurs", "test_cv17")


def collapse_loops(t: str, k: int = 3) -> str:
    w, out = t.split(), []
    for x in w:
        if len(out) >= k and all(o == x for o in out[-k:]):
            continue
        out.append(x)
    return " ".join(out)


def batches(rows, store, bs_sec=240.0, max_bs=32):
    rows = sorted(rows, key=lambda r: r["n"])
    i = 0
    while i < len(rows):
        j, mx = i, 0
        while j < len(rows) and j - i < max_bs and max(mx, rows[j]["n"] / 16000) * (j - i + 1) <= bs_sec:
            mx = max(mx, rows[j]["n"] / 16000); j += 1
        j = max(j, i + 1)
        rr = rows[i:j]
        yield rr, [store.wave(r["shard"], r["off"], r["n"]).astype(np.float32) / 32768.0 for r in rr]
        i = j


def run_whisper(name, rows_by_split, store, dev):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    mid = "openai/" + name
    proc = WhisperProcessor.from_pretrained(mid)
    model = WhisperForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.float16).to(dev).eval()
    res = {}
    for sp, rows in rows_by_split.items():
        recs, t0 = [], time.time()
        for rr, waves in batches(rows, store, 200.0, 16):
            f = proc.feature_extractor(waves, sampling_rate=16000, return_tensors="pt").input_features.to(dev, torch.float16)
            mx = max(len(w) for w in waves) / 16000
            with torch.no_grad():
                ids = model.generate(f, language="ne", task="transcribe", num_beams=1, do_sample=False,
                                     max_new_tokens=int(min(440, 40 * mx + 24)), return_timestamps=False)
            for r, h in zip(rr, proc.batch_decode(ids, skip_special_tokens=True)):
                recs.append({"id": r["id"], "ref": r["text"], "hyp_raw": h, "hyp": collapse_loops(h), "dur": r["dur"]})
        res[sp] = (recs, time.time() - t0)
    return res


def run_mms(rows_by_split, store, dev):
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    mid = "facebook/mms-1b-all"
    proc = AutoProcessor.from_pretrained(mid, target_lang="npi")
    model = Wav2Vec2ForCTC.from_pretrained(mid, target_lang="npi", ignore_mismatched_sizes=True, torch_dtype=torch.float16).to(dev).eval()
    res = {}
    for sp, rows in rows_by_split.items():
        recs, t0 = [], time.time()
        for rr, waves in batches(rows, store, 300.0, 32):
            x = proc(waves, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.no_grad():
                lg = model(x.input_values.to(dev, torch.float16)).logits
            for r, h in zip(rr, proc.batch_decode(lg.argmax(-1).cpu())):
                recs.append({"id": r["id"], "ref": r["text"], "hyp_raw": h, "hyp": h, "dur": r["dur"]})
        res[sp] = (recs, time.time() - t0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/work/shrota3/cache")
    ap.add_argument("--models", nargs="+", default=["whisper-small", "whisper-large-v3", "mms-1b-all"])
    ap.add_argument("--out", default="/work/runs/baselines")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = read_manifest(Path(a.cache) / "manifest.jsonl")
    by = {sp: [r for r in rows if r["split"] == sp] for sp in SPLITS}
    store = ShardStore(a.cache)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    try:
        summary = json.load(open(out / "baselines_v3.json"))  # merge: keep earlier systems
    except Exception:  # noqa: BLE001
        summary = {}
    for m in a.models:
        t0 = time.time()
        res = run_mms(by, store, dev) if m.startswith("mms") else run_whisper(m, by, store, dev)
        summary[m] = {}
        for sp, (recs, secs) in res.items():
            refs = [r["ref"] for r in recs]
            sc = metrics.score(refs, [r["hyp"] for r in recs])
            raw = metrics.score(refs, [r["hyp_raw"] for r in recs])
            dur = sum(r["dur"] for r in recs)
            summary[m][sp] = {**sc, "wer_unguarded": raw["wer"], "n": len(recs), "audio_h": round(dur / 3600, 2), "gpu_rtf": round(secs / dur, 4)}
            with open(out / f"{m}_{sp}.jsonl", "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[{m}] {sp}: WER {sc['wer']} CER {sc['cer']} lenient {sc['wer_lenient']} (unguarded {raw['wer']}) n={len(recs)}", flush=True)
        print(f"[{m}] done in {time.time()-t0:.0f}s", flush=True)
        json.dump(summary, open(out / "baselines_v3.json", "w"), indent=1)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
