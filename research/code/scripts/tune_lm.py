#!/usr/bin/env python3
"""Tune CTC prefix-beam-search + n-gram shallow fusion (alpha, beta, beam) on DEV ONLY, then report greedy vs beam+LM on
the frozen test sets with the dev-chosen setting (no test-set tuning).  Beam search runs in a CPU process pool.

    python scripts/tune_lm.py --ckpt /work/runs/base/best.pt --lm /work/shrota3/cache/lm3.gz --out reports/lm_tune_base.json
"""
from __future__ import annotations
import argparse
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from shrota.features import LogMelExtractor
from shrota3 import metrics
from shrota3.data import ASRDataset, ShardStore, collate, read_manifest
from shrota3.decode import NgramLM, beam_search, greedy
from shrota3.export import load_model
from shrota3.tokenizer import SpmTokenizer

_G = {}




def _job(a):
    lp, alpha, beta, beam = a
    return beam_search(lp, _G["tok"], _G["lm"], alpha, beta, beam)


def logprobs(model, fe, rows, store, dev, chunk=0):
    out, refs = [], []
    ds = ASRDataset(rows, store, None, train=False)
    for i in range(len(rows)):
        b = collate([ds[i]])
        feats = fe(b["wave"].to(dev))[:, : int(b["wave_lens"][0]) // 160]
        with torch.no_grad():
            lp, _ = model.log_probs(feats, chunk=chunk)
        out.append(lp[0].cpu().numpy()); refs.append(b["texts"][0])
    return out, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lm", required=True)
    ap.add_argument("--cache", default="/work/shrota3/cache")
    ap.add_argument("--dev-n", type=int, default=150)
    ap.add_argument("--test-n", type=int, default=0, help="0 = all")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--alphas", type=float, nargs="*", default=[0.2, 0.4, 0.6, 0.9])
    ap.add_argument("--betas", type=float, nargs="*", default=[0.0, 1.0, 2.0])
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cache, dev = Path(a.cache), torch.device(a.device if torch.cuda.is_available() else "cpu")
    spm = str(cache / "spm512.model")
    model = load_model(a.ckpt, dev).to(dev)
    fe = LogMelExtractor().to(dev).eval()
    st = json.load(open(cache / "cmvn.json")); fe.set_cmvn(torch.tensor(st["mean"]), torch.tensor(st["std"]))
    rows = read_manifest(cache / "manifest.jsonl"); store = ShardStore(cache)
    tok = SpmTokenizer(spm)
    t0 = time.time()
    devrows = [r for r in rows if r["split"] == "dev_slr54"][: a.dev_n] + [r for r in rows if r["split"] == "dev_fleurs"][: a.dev_n]
    dlp, drefs = logprobs(model, fe, devrows, store, dev)
    g = metrics.score(drefs, [greedy(x, tok) for x in dlp])
    print(f"[dev] greedy WER {g['wer']} CER {g['cer']} ({len(devrows)} utts)", flush=True)
    grid, res = list(itertools.product(a.alphas, a.betas)), {}
    _G["tok"], _G["lm"] = tok, NgramLM.load(a.lm)  # loaded once, shared by forked workers (copy-on-write)
    import resource
    print(f"[lm] loaded, parent RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB", flush=True)
    with Pool(a.procs) as pool:
        for al, be in grid:
            h = pool.map(_job, [(x, al, be, a.beam) for x in dlp], chunksize=4)
            s = metrics.score(drefs, h)
            res[f"{al}_{be}"] = {"wer": s["wer"], "cer": s["cer"]}
            print(f"[dev] alpha={al} beta={be}: WER {s['wer']} CER {s['cer']}  ({time.time()-t0:.0f}s)", flush=True)
        best = min(res, key=lambda k: res[k]["wer"]); bal, bbe = map(float, best.split("_"))
        report = {"ckpt": a.ckpt, "dev_greedy": {"wer": g["wer"], "cer": g["cer"]}, "dev_grid": res, "chosen": {"alpha": bal, "beta": bbe, "beam": a.beam,
                  "rule": "min dev WER; test never used for tuning"}, "test": {}}
        for sp in ("test_slr54", "test_fleurs", "test_cv17"):
            rr = [r for r in rows if r["split"] == sp]
            rr = rr[: a.test_n] if a.test_n else rr
            lps, refs = logprobs(model, fe, rr, store, dev)
            gs = metrics.score(refs, [greedy(x, tok) for x in lps])
            hs = pool.map(_job, [(x, bal, bbe, a.beam) for x in lps], chunksize=4)
            bs = metrics.score(refs, hs)
            report["test"][sp] = {"n": len(rr), "greedy": {k: gs[k] for k in ("wer", "cer", "wer_lenient")}, "beam_lm": {k: bs[k] for k in ("wer", "cer", "wer_lenient")}}
            print(f"[test] {sp} n={len(rr)} greedy WER {gs['wer']} CER {gs['cer']} | beam+LM WER {bs['wer']} CER {bs['cer']}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1)
    print("[done]", a.out, flush=True)


if __name__ == "__main__":
    main()
