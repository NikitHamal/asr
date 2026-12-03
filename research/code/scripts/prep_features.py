#!/usr/bin/env python3
"""Compute global CMVN from train audio, train SentencePiece models (256/512/1024) and report CTC feasibility.

    python scripts/prep_features.py --cache /work/shrota3/cache [--vocab 512]
Writes cmvn.json, spm{V}.model/.vocab and prep_report.json next to the manifest.
"""
from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from shrota.features import LogMelExtractor
from shrota3.data import ShardStore, read_manifest
from shrota3.text import normalize_asr
from shrota3.tokenizer import SpmTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/work/shrota3/cache")
    ap.add_argument("--n-cmvn", type=int, default=4000)
    ap.add_argument("--vocabs", nargs="*", type=int, default=[256, 512, 1024])
    a = ap.parse_args()
    cache = Path(a.cache)
    rows = read_manifest(cache / "manifest.jsonl")
    train = [r for r in rows if r["split"] == "train"]
    random.Random(0).shuffle(train)
    store, fe = ShardStore(cache), LogMelExtractor()
    s1 = torch.zeros(80, dtype=torch.float64); s2 = torch.zeros(80, dtype=torch.float64); n = 0
    for r in train[: a.n_cmvn]:
        w = torch.from_numpy(store.wave(r["shard"], r["off"], r["n"]).astype(np.float32) / 32768.0)
        m = fe(w, normalize=False).double()
        s1 += m.sum(0); s2 += (m ** 2).sum(0); n += m.size(0)
    mean = s1 / n
    std = (s2 / n - mean ** 2).clamp(min=1e-6).sqrt()
    json.dump({"mean": mean.tolist(), "std": std.tolist(), "frames": n}, open(cache / "cmvn.json", "w"))
    print(f"[cmvn] {n:,} frames  mean[0..3]={mean[:3].tolist()} std[0..3]={std[:3].tolist()}", flush=True)

    texts = [r["text"] for r in train]
    uniq = sorted(set(texts))
    report = {"cmvn_frames": n, "train_unique_texts": len(uniq), "vocab": {}}
    for V in a.vocabs:
        tok = SpmTokenizer.train(uniq, cache / f"spm{V}", V)
        feas, ratio, nt = 0, [], 0
        sample = train[:20000]
        for r in sample:
            u = len(tok.encode(r["text"]))
            t_enc = max(1, int(r["dur"] * 25))
            feas += u >= t_enc
            ratio.append(t_enc / max(1, u)); nt += u
        report["vocab"][V] = {"ctc_infeasible_pct": round(100 * feas / len(sample), 4),
                              "frames_per_token_mean": round(float(np.mean(ratio)), 2),
                              "frames_per_token_p05": round(float(np.percentile(ratio, 5)), 2),
                              "tokens_per_sec": round(nt / sum(r["dur"] for r in sample), 2)}
        print(f"[spm{V}] {report['vocab'][V]}", flush=True)
    json.dump(report, open(cache / "prep_report.json", "w"), indent=1)
    print("[prep_features] ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
