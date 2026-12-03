#!/usr/bin/env python3
"""Build the static browser release (GitHub Pages) for a Shrota v3 run.

    python scripts/web_release.py --onnx export/iv_base/shrota3_iv_base_int8.onnx --lm cache/lm4.gz \
        --cache cache_iv --out /work/release/web --tag iv_base

Produces (all leak-free: samples come from frozen *test* splits, the LM never saw dev/test text):
    model.int8.onnx, cmvn.json, tokenizer.json, lm.json.gz   (pruned word 3-gram, CSR, same maths as NgramLM)
    samples/*.wav + samples.json                              (unseen test clips + python reference outputs)
    parity.json                                               (python greedy/beam/romanized outputs for the JS tests)
    lm_eval.json                                              (greedy vs pruned-LM beam WER/CER on the frozen test sets)
"""
from __future__ import annotations
import argparse
import gzip
import json
import math
import random
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

from shrota3 import metrics
from shrota3.data import ShardStore, read_manifest
from shrota3.decode import NgramLM, beam_search
from shrota3.romanize import Romanizer
from shrota3.tokenizer import SpmTokenizer

UNK_PEN = 0.01


class PrunedLM:
    """Reference implementation of the browser LM (identical maths to docs/lib/lm.js)."""

    def __init__(self, d: dict):
        self.order, self.D, self.V, self.N = d["order"], d["D"], d["V"], d["N"]
        self.words = d["words"]
        self.id = {w: i for i, w in enumerate(self.words)}
        self.uni = d["uni"]
        self.bi = {}
        for j, c in enumerate(d["bc"]):
            s, e = d["bo"][j], d["bo"][j + 1]
            self.bi[c] = (d["bt"][j], d["bn"][j], dict(zip(d["bw"][s:e], d["bk"][s:e])))
        self.tri = {}
        Vk = len(self.words)
        for j, c in enumerate(d["tc"]):
            s, e = d["to"][j], d["to"][j + 1]
            self.tri[c] = (d["tt"][j], d["tn"][j], dict(zip(d["tw"][s:e], d["tk"][s:e])))
        self.Vk = Vk

    def logprob(self, hist: tuple, w: str) -> float:
        h = (["<s>"] * (self.order - 1) + list(hist))[-(self.order - 1):]
        wi = self.id.get(w, -1)
        cnt = self.uni[wi] if wi >= 0 else 0
        p = (cnt + UNK_PEN) / (self.N + UNK_PEN * (self.V + 1))
        hi = [self.id.get(x, -1) for x in h]
        for k in range(1, self.order):
            ctx = hi[len(hi) - k:]
            if min(ctx) < 0:
                continue
            key = ctx[0] if k == 1 else ctx[0] * self.Vk + ctx[1]
            ent = (self.bi if k == 1 else self.tri).get(key)
            if ent is None:
                continue
            tot, nt, dd = ent
            c = dd.get(wi, 0) if wi >= 0 else 0
            p = max(c - self.D, 0) / tot + (self.D * nt / tot) * p
        return math.log(p)


def prune_lm(lm: NgramLM, min_uni: int, min_bi: int, min_tri: int, min_ctx_bi: int, min_ctx_tri: int) -> dict:
    assert lm.order == 3
    uni = lm.c[0][()]
    words = [w for w, c in sorted(uni.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_uni and w != "</s>"]
    words = ["</s>", "<s>"] + words
    wid = {w: i for i, w in enumerate(words)}
    ucnt = [uni.get(w, 0) if w != "<s>" else 0 for w in words]
    d = {"order": 3, "D": lm.D, "V": lm.V, "N": lm.N, "words": words, "uni": ucnt}

    def csr(level: int, min_c: int, min_ctx: int, keyf):
        ctxs, offs, tot, nt, ws, ks = [], [0], [], [], [], []
        items = []
        for ctx, cn in lm.c[level].items():
            if len(ctx) != level or any(x not in wid for x in ctx):
                continue
            t = lm.tot[level][ctx]
            if t < min_ctx:
                continue
            ents = sorted((wid[w], c) for w, c in cn.items() if c >= min_c and w in wid)
            if not ents:
                continue
            items.append((keyf([wid[x] for x in ctx]), t, len(cn), ents))
        items.sort(key=lambda x: x[0])
        for key, t, n, ents in items:
            ctxs.append(key); tot.append(t); nt.append(n)
            ws.extend(e[0] for e in ents); ks.extend(e[1] for e in ents)
            offs.append(len(ws))
        return ctxs, offs, tot, nt, ws, ks

    Vk = len(words)
    bc, bo, bt, bn, bw, bk = csr(1, min_bi, min_ctx_bi, lambda x: x[0])
    tc, to, tt, tn, tw, tk = csr(2, min_tri, min_ctx_tri, lambda x: x[0] * Vk + x[1])
    d.update(bc=bc, bo=bo, bt=bt, bn=bn, bw=bw, bk=bk, tc=tc, to=to, tt=tt, tn=tn, tw=tw, tk=tk)
    return d


_G = {}


def _job(a):
    lp, alpha, beta, beam = a
    return beam_search(lp, _G["tok"], _G["lm"], alpha, beta, beam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--lm", required=True)
    ap.add_argument("--cache", default="/work/shrota3/cache_iv")
    ap.add_argument("--cmvn", default=None)
    ap.add_argument("--out", default="/work/release/web")
    ap.add_argument("--tag", default="model")
    ap.add_argument("--min-uni", type=int, default=3)
    ap.add_argument("--min-bi", type=int, default=2)
    ap.add_argument("--min-tri", type=int, default=2)
    ap.add_argument("--min-ctx-bi", type=int, default=2)
    ap.add_argument("--min-ctx-tri", type=int, default=2)
    ap.add_argument("--n-samples", type=int, default=4, help="per test split")
    ap.add_argument("--eval-max", type=int, default=0, help="0 = full frozen test sets for the LM eval")
    ap.add_argument("--alphas", type=float, nargs="*", default=[0.15, 0.25, 0.35])
    ap.add_argument("--betas", type=float, nargs="*", default=[1.0, 2.0, 3.0])
    a = ap.parse_args()
    out = Path(a.out); (out / "samples").mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    import onnxruntime as ort
    from shrota.features import LogMelExtractor
    import torch

    tok = SpmTokenizer(cache / "spm512.model")
    _G["tok"] = tok
    pieces = [tok.piece(i) for i in range(tok.vocab_size)]
    json.dump({"pieces": pieces, "blank": 0}, open(out / "tokenizer.json", "w"), ensure_ascii=False)
    cm = a.cmvn or str(cache / "cmvn.json")
    shutil.copy(cm, out / "cmvn.json")
    shutil.copy(a.onnx, out / "model.int8.onnx")

    # ---- pruned LM ------------------------------------------------------------------------------
    full = NgramLM.load(a.lm)
    d = prune_lm(full, a.min_uni, a.min_bi, a.min_tri, a.min_ctx_bi, a.min_ctx_tri)
    raw = json.dumps(d, separators=(",", ":"), ensure_ascii=False).encode()
    with gzip.open(out / "lm.json.gz", "wb", compresslevel=9) as f:
        f.write(raw)
    print(f"[lm] words kept {len(d['words']):,}/{full.V:,} bigram ctx {len(d['bc']):,} trigram ctx {len(d['tc']):,} "
          f"entries {len(d['bw']):,}/{len(d['tw']):,} -> {len(raw)/1e6:.1f} MB json, "
          f"{(out/'lm.json.gz').stat().st_size/1e6:.1f} MB gz", flush=True)
    del full
    lm = PrunedLM(d)
    _G["lm"] = lm

    # ---- ONNX session + features ------------------------------------------------------------------
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(out / "model.int8.onnx"), so, providers=["CPUExecutionProvider"])
    fe = LogMelExtractor().eval()
    st = json.load(open(cm)); fe.set_cmvn(torch.tensor(st["mean"]), torch.tensor(st["std"]))
    store = ShardStore(cache)
    rows = read_manifest(cache / "manifest.jsonl")

    def logp_of(row):
        w = store.wave(row["shard"], row["off"], row["n"]).astype(np.float32) / 32768.0
        with torch.no_grad():
            f = fe(torch.from_numpy(w)[None]).numpy()
        return sess.run(None, {"feats": f})[0][0], w

    # ---- LM weights: dev-only grid (dev_slr54 + dev_fleurs + dev_iv), then ONE frozen-test report ------------------
    rng = random.Random(0)
    dev_rows = []
    for s in ("dev_slr54", "dev_fleurs", "dev_iv"):
        r = [x for x in rows if x["split"] == s]; rng.shuffle(r); dev_rows += r[:100]
    dev_lp = [logp_of(r)[0] for r in dev_rows]; dev_ref = [r["text"] for r in dev_rows]
    pool = Pool(16)
    grid = {}
    for al in a.alphas:
        for be in a.betas:
            hyp = pool.map(_job, [(lp, al, be, 16) for lp in dev_lp])
            grid[f"{al}_{be}"] = metrics.score(dev_ref, hyp)
    greedy_dev = [tok.decode(tok.collapse(lp.argmax(-1).tolist())) for lp in dev_lp]
    print("[dev greedy]", metrics.score(dev_ref, greedy_dev), flush=True)
    best = min(grid, key=lambda k: grid[k]["wer"])
    alpha, beta = [float(x) for x in best.split("_")]
    print("[lm] dev grid", {k: round(v["wer"], 2) for k, v in grid.items()}, "-> chosen", best, flush=True)

    report = {"alpha": alpha, "beta": beta, "beam": 16, "dev_grid": {k: v["wer"] for k, v in grid.items()}, "test": {}}
    for sp in ("test_slr54", "test_fleurs", "test_cv17", "test_iv"):
        rr = [x for x in rows if x["split"] == sp]
        if not rr:
            continue
        if a.eval_max:
            rr = rr[: a.eval_max]
        lps = [logp_of(r)[0] for r in rr]; refs = [r["text"] for r in rr]
        g = [tok.decode(tok.collapse(lp.argmax(-1).tolist())) for lp in lps]
        b = pool.map(_job, [(lp, alpha, beta, 16) for lp in lps])
        report["test"][sp] = {"n": len(rr), "greedy": metrics.score(refs, g), "beam_lm": metrics.score(refs, b)}
        print(sp, report["test"][sp], flush=True)
    json.dump(report, open(out / "lm_eval.json", "w"), indent=1)

    # ---- unseen sample clips + python reference outputs --------------------------------------------------
    rom_s, rom_c = Romanizer("standard"), Romanizer("casual")
    samples = []
    for sp in ("test_fleurs", "test_slr54", "test_cv17", "test_iv"):
        cand = [x for x in rows if x["split"] == sp and 3.0 <= x["dur"] <= 11.0]
        rng.shuffle(cand)
        for r in cand[: a.n_samples]:
            lp, w = logp_of(r)
            g = tok.decode(tok.collapse(lp.argmax(-1).tolist()))
            b = beam_search(lp, tok, lm, alpha, beta, 16)
            fn = f"samples/{sp}_{len(samples):02d}.wav"
            sf.write(out / fn, w, 16000, subtype="PCM_16")
            samples.append({"file": fn, "split": sp, "dur": round(r["dur"], 2), "ref": r["text"], "greedy": g, "beam": b,
                            "rom_standard": rom_s(b), "rom_casual": rom_c(b),
                            "wer_greedy": metrics.score([r["text"]], [g])["wer"], "wer_beam": metrics.score([r["text"]], [b])["wer"]})
    json.dump({"tag": a.tag, "alpha": alpha, "beta": beta, "samples": samples}, open(out / "samples.json", "w"), ensure_ascii=False, indent=1)
    par = [{"file": s["file"], "greedy": s["greedy"], "beam": s["beam"], "rom_standard": s["rom_standard"], "rom_casual": s["rom_casual"]} for s in samples]
    # extra romanizer vectors (conjuncts, numbers, loan-words, code-switching)
    tests = ["नेपाली भाषा राम्रो छ", "म आज कम्प्युटरमा काम गर्छु", "१२३ जना मानिस आए", "पञ्च संसार सम्बन्ध क्षेत्र ज्ञान", "तपाईंलाई कस्तो छ? hello world",
             "हुन्छ छैन थियो मोबाइलमा फोन गर्नुहोस्।", "श्रीमान् प्रधानमन्त्री काठमाडौं पोखरा", "हामीले स्कुलबाट अस्पताल हिँड्यौं"]
    json.dump({"samples": par, "rom": [{"in": t, "standard": rom_s(t), "casual": rom_c(t)} for t in tests],
               "alpha": alpha, "beta": beta}, open(out / "parity.json", "w"), ensure_ascii=False, indent=1)
    print("[release] done ->", out, flush=True)


if __name__ == "__main__":
    main()
