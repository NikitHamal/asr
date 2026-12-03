#!/usr/bin/env python3
"""Full evaluation of a Shrota v3 checkpoint on the frozen test splits (+ error analysis).

    python scripts/eval_v3.py --ckpt runs/base/best.pt --cache /work/shrota3/cache --splits test_slr54 test_fleurs test_cv17 \
        --lm /work/shrota3/cache/lm3.gz --out reports/base_eval.json

Reports per split and per decoding mode: strict WER / CER / orthography-lenient WER / sentence-exact, offline vs
320 ms chunked streaming, greedy vs beam+LM, 1-thread-equivalent RTF, and the 15 worst utterances for error analysis.
No test text is ever seen by the LM (see build_lm.py) and `test_*` splits are never in any training split.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", default="/work/shrota3/cache")
    ap.add_argument("--spm", default=None)
    ap.add_argument("--splits", nargs="*", default=["test_slr54", "test_fleurs", "test_cv17"])
    ap.add_argument("--lm", default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--max-utts", type=int, default=0)
    ap.add_argument("--stream-chunk", type=int, default=8)
    ap.add_argument("--out", default="reports/eval.json")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cache = Path(a.cache)
    dev = torch.device(a.device)
    tok = SpmTokenizer(a.spm or cache / "spm512.model")
    model = load_model(a.ckpt, dev).to(dev)
    fe = LogMelExtractor().to(dev).eval()
    st = json.load(open(cache / "cmvn.json"))
    fe.set_cmvn(torch.tensor(st["mean"]), torch.tensor(st["std"]))
    lm = NgramLM.load(a.lm) if a.lm else None
    rows = read_manifest(cache / "manifest.jsonl")
    store = ShardStore(cache)
    report = {"ckpt": a.ckpt, "params_M": round(model.n_params() / 1e6, 2), "splits": {}}
    for sp in a.splits:
        rr = [r for r in rows if r["split"] == sp]
        if a.max_utts:
            rr = rr[: a.max_utts]
        ds = ASRDataset(rr, store, None, train=False)
        modes = {"greedy_offline": [], "greedy_stream": [], "beam_lm_offline": []}
        refs, audio_s, t_inf = [], 0.0, 0.0
        for i in range(len(rr)):
            b = collate([ds[i]])
            feats = fe(b["wave"].to(dev))[:, : int(b["wave_lens"][0]) // 160]
            t0 = time.time()
            with torch.no_grad():
                lp, _ = model.log_probs(feats, chunk=0)
            t_inf += time.time() - t0
            audio_s += rr[i]["dur"]
            lp0 = lp[0].cpu().numpy()
            refs.append(b["texts"][0])
            modes["greedy_offline"].append(greedy(lp0, tok))
            with torch.no_grad():
                lps, _ = model.log_probs(feats, chunk=a.stream_chunk)
            modes["greedy_stream"].append(greedy(lps[0].cpu().numpy(), tok))
            if lm is not None:
                modes["beam_lm_offline"].append(beam_search(lp0, tok, lm, a.alpha, a.beta, a.beam))
        res = {m: metrics.score(refs, h) for m, h in modes.items() if h}
        worst = sorted(range(len(refs)), key=lambda i: -metrics.edit_distance(refs[i].split(), modes["greedy_offline"][i].split()))[:15]
        res["rtf_encoder_cpu"] = round(t_inf / max(audio_s, 1e-6), 4)
        res["worst15"] = [{"id": rr[i]["id"], "ref": refs[i], "hyp": modes["greedy_offline"][i]} for i in worst]
        report["splits"][sp] = res
        print(sp, {m: (v["wer"], v["cer"], v["wer_lenient"]) for m, v in res.items() if isinstance(v, dict) and "wer" in v}, "RTF", res["rtf_encoder_cpu"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
