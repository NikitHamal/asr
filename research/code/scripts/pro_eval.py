#!/usr/bin/env python3
"""Frozen-test evaluation + browser release folder for a w2v-BERT CTC (char) checkpoint.

  python scripts/pro_eval.py --ckpt runs/x/best.pt --export export/x --lm lm.json.gz --cache cache_iv --out release/x --label "..."

* logp for dev/test on GPU (torch); greedy + prefix-beam with the pruned word-3-gram (alpha/beta grid on DEV only, then ONE frozen-test report)
* int8 ONNX parity: greedy WER/CER of model.int8.onnx on a test subset vs torch greedy on the same clips
* release folder: model.int8.onnx, tokenizer.json, fbank.json, lm.json.gz, meta.json, bench.json, samples/ + samples.json (unseen test clips)
"""
from __future__ import annotations
import argparse, gzip, json, random, shutil, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from shrota3 import metrics  # noqa: E402
from shrota3.data import ASRDataset, ShardStore, collate, read_manifest  # noqa: E402
from shrota3.decode import beam_search  # noqa: E402
from shrota3.romanize import Romanizer  # noqa: E402
from teacher_w2vbert_ctc import CharTok, batch_inputs, load_model  # noqa: E402
from web_release import PrunedLM  # noqa: E402

SPLITS = ("test_slr54", "test_fleurs", "test_cv17", "test_iv")
_G = {}


class PieceTok:
    """beam_search shim: id 0 blank, id 1 '|' -> '▁' (word start), others chars."""
    def __init__(self, chars):
        self.pieces = ["<pad>", "\u2581"] + list(chars[2:])
    def piece(self, c): return self.pieces[c]


def _job(a):
    lp, al, be, bm = a
    return beam_search(lp, _G["tok"], _G["lm"], al, be, bm)


@torch.no_grad()
def logps(model, fx, rows, store, dev, bs_sec=300.0):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["n"])
    ds = ASRDataset([rows[i] for i in order], store, None, train=False)
    out = [None] * len(rows); i = 0
    while i < len(order):
        j, mx = i, 0
        while j < len(order) and max(mx, rows[order[j]]["n"] / 16000) * (j - i + 1) <= bs_sec:
            mx = max(mx, rows[order[j]]["n"] / 16000); j += 1
        j = max(j, i + 1)
        b = collate([ds[k] for k in range(i, j)])
        f, m = batch_inputs(fx, b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_features=f, attention_mask=m).logits
        lp = lg.float().log_softmax(-1).cpu().numpy()
        nl = m.sum(1).cpu().numpy() if lp.shape[1] == m.shape[1] else None
        for k in range(i, j):
            T = lp.shape[1]
            if nl is not None: T = int(nl[k - i])
            else:  # adapter downsamples x2 : valid frames = ceil(len/2)
                T = min(lp.shape[1], int(np.ceil(int(m[k - i].sum()) / 2)))
            out[order[k]] = lp[k - i, :T]
        i = j
    return out


def greedy_text(lp, ct):
    return ct.decode(lp.argmax(-1).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--export", required=True); ap.add_argument("--lm", required=True)
    ap.add_argument("--cache", default="/work/shrota3/cache_iv"); ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="Shrota-Pro"); ap.add_argument("--size-label", default="")
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.2, 0.35, 0.5, 0.7]); ap.add_argument("--betas", nargs="+", type=float, default=[0.5, 1.5, 2.5])
    ap.add_argument("--n-samples", type=int, default=3); ap.add_argument("--onnx-n", type=int, default=120)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: max clips per split"); ap.add_argument("--bench-extra", default=None, help="json file with extra rows (teacher etc)")
    a = ap.parse_args()
    out = Path(a.out); (out / "samples").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ct = CharTok(s["chars"][2:]); tok = PieceTok(s["chars"])
    model = load_model(len(s["chars"]), dev, num_hidden_layers=s.get("n_layers")); model.load_state_dict(s["model"], strict=False); model.eval()
    from transformers import AutoFeatureExtractor
    from shrota3.w2v_fbank import GPUFbank
    fx = GPUFbank(AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0"), dev)
    rows = read_manifest(Path(a.cache) / "manifest.jsonl"); store = ShardStore(a.cache)
    if a.limit:
        seen = {}; keep = []
        for r in rows:
            if r["split"] in SPLITS + ("dev_slr54", "dev_fleurs", "dev_iv"):
                seen[r["split"]] = seen.get(r["split"], 0) + 1
                if seen[r["split"]] <= a.limit: keep.append(r)
        rows = keep
    lm = PrunedLM(json.loads(gzip.open(a.lm).read())); _G.update(tok=tok, lm=lm)
    pool = Pool(18)
    rng = random.Random(0)
    devr = []
    for sp in ("dev_slr54", "dev_fleurs", "dev_iv"):
        r = [x for x in rows if x["split"] == sp]; rng.shuffle(r); devr += r[:150]
    dlp = logps(model, fx, devr, store, dev); dref = [r["text"] for r in devr]
    print("[dev greedy]", metrics.score(dref, [greedy_text(l, ct) for l in dlp]), flush=True)
    grid = {}
    for al in a.alphas:
        for be in a.betas:
            grid[(al, be)] = metrics.score(dref, pool.map(_job, [(l, al, be, 16) for l in dlp]))["wer"]
    (alpha, beta) = min(grid, key=grid.get)
    print("[lm] dev grid", {f"{k[0]}_{k[1]}": round(v, 2) for k, v in grid.items()}, "->", alpha, beta, flush=True)
    rep = {"alpha": alpha, "beta": beta, "beam": 16, "dev_grid": {f"{k[0]}_{k[1]}": v for k, v in grid.items()}, "test": {}}
    lps_by = {}
    for sp in SPLITS:
        rr = [r for r in rows if r["split"] == sp]
        if not rr: continue
        t0 = time.time(); lps = logps(model, fx, rr, store, dev); refs = [r["text"] for r in rr]; lps_by[sp] = (rr, lps)
        g = [greedy_text(l, ct) for l in lps]
        b = pool.map(_job, [(l, alpha, beta, 16) for l in lps], chunksize=8)
        rep["test"][sp] = {"n": len(rr), "greedy": metrics.score(refs, g), "beam_lm": metrics.score(refs, b)}
        print(sp, rep["test"][sp], f"{time.time()-t0:.0f}s", flush=True)
    # ---- int8 ONNX check ------------------------------------------------------------------------------------
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(Path(a.export) / "model.int8.onnx"), so, providers=["CPUExecutionProvider"])
    rep["onnx_int8"] = {}
    for sp in ("test_fleurs", "test_iv", "test_slr54"):
        if sp not in lps_by: continue
        rr, lps = lps_by[sp]; idx = list(range(len(rr))); random.Random(1).shuffle(idx); idx = idx[: a.onnx_n]
        refs, th, oh = [], [], []; t_on = 0.0; dur = 0.0
        for i in idx:
            w = store.wave(rr[i]["shard"], rr[i]["off"], rr[i]["n"]).astype(np.float32) / 32768.0
            f, _ = fx([w]); t0 = time.time(); o = sess.run(None, {"feats": f.cpu().numpy()})[0][0]; t_on += time.time() - t0; dur += len(w) / 16000
            refs.append(rr[i]["text"]); th.append(greedy_text(lps[i], ct)); oh.append(greedy_text(o, ct))
        rep["onnx_int8"][sp] = {"n": len(idx), "torch_greedy": metrics.score(refs, th), "onnx_int8_greedy": metrics.score(refs, oh), "rtf_8threads": t_on / dur}
        print("[int8]", sp, rep["onnx_int8"][sp], flush=True)
    json.dump(rep, open(out / "lm_eval.json", "w"), indent=1)
    # ---- release folder ------------------------------------------------------------------------------------
    ex = Path(a.export)
    shutil.copy(ex / "model.int8.onnx", out / "model.int8.onnx"); shutil.copy(ex / "fbank.json", out / "fbank.json"); shutil.copy(a.lm, out / "lm.json.gz")
    json.dump({"pieces": tok.pieces, "blank": 0}, open(out / "tokenizer.json", "w"), ensure_ascii=False)
    size_mb = round((out / "model.int8.onnx").stat().st_size / 1e6)
    json.dump({"label": a.label, "type": "w2v-ctc", "alpha": alpha, "beta": beta, "size_mb": size_mb, "layers": s.get("n_layers"), "step": s.get("step")},
              open(out / "meta.json", "w"), ensure_ascii=False)
    rom_s, rom_c = Romanizer("standard"), Romanizer("casual")
    samples = []
    for sp in ("test_fleurs", "test_slr54", "test_cv17", "test_iv"):
        if sp not in lps_by: continue
        rr, lps = lps_by[sp]
        cand = [i for i, r in enumerate(rr) if 3.0 <= r["dur"] <= 11.0]; random.Random(7).shuffle(cand)
        for i in cand[: a.n_samples]:
            r = rr[i]; w = store.wave(r["shard"], r["off"], r["n"]).astype(np.float32) / 32768.0
            g = greedy_text(lps[i], ct); bb = beam_search(lps[i], tok, lm, alpha, beta, 16)
            fn = f"samples/{sp}_{len(samples):02d}.wav"; sf.write(out / fn, w, 16000, subtype="PCM_16")
            samples.append({"file": fn, "split": sp, "dur": round(r["dur"], 2), "ref": r["text"], "greedy": g, "beam": bb,
                            "rom_standard": rom_s(bb), "rom_casual": rom_c(bb),
                            "wer_greedy": metrics.score([r["text"]], [g])["wer"], "wer_beam": metrics.score([r["text"]], [bb])["wer"]})
    json.dump({"alpha": alpha, "beta": beta, "samples": samples}, open(out / "samples.json", "w"), ensure_ascii=False, indent=1)
    # ---- benchmark table (app.js format) ------------------------------------------------------------------
    cell = lambda k: {sp: [rep["test"][sp][k]["wer"], rep["test"][sp][k]["cer"]] for sp in rep["test"]}
    rows_b = [{"name": f"{a.label} + LM", "note": "beam + pruned word 3-gram (weights tuned on dev)", "size": a.size_label or f"{size_mb} MB int8", "mine": True, "res": cell("beam_lm")},
              {"name": f"{a.label} greedy", "note": "same model, argmax", "size": a.size_label or f"{size_mb} MB int8", "res": cell("greedy")}]
    if a.bench_extra: rows_b += json.load(open(a.bench_extra))
    json.dump({"rows": rows_b, "footnote": "WER / CER %, strict. Frozen test splits are speaker- and sentence-disjoint from all training data (all leak checks = 0). "
               "LM weights tuned on dev only. IndicVoices = held-out speakers of the official release. Zero-shot baselines use the same normaliser."},
              open(out / "bench.json", "w"), ensure_ascii=False, indent=1)
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
