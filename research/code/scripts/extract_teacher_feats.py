#!/usr/bin/env python3
"""Run the fine-tuned w2v-BERT-2.0 teacher ONCE over the clean *train* split and store frame-level targets for KD
(see shrota3/kd.py).  dev/test splits are never touched.  Resumable per shard.

    python scripts/extract_teacher_feats.py --ckpt /work/runs/teacher/best.pt --out /work/shrota3/cache/kd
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

from scripts.teacher_w2vbert_ctc import CharTok, batch_inputs, load_model
from shrota3.data import ASRDataset, BucketBatchSampler, ShardStore, collate, read_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", default="/work/shrota3/cache")
    ap.add_argument("--out", default="/work/shrota3/cache/kd")
    ap.add_argument("--splits", nargs="*", default=["train"])  # NEVER dev/test
    ap.add_argument("--bs-sec", type=float, default=300.0)
    ap.add_argument("--shard-frames", type=int, default=250_000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    assert not any(s.startswith(("dev", "test")) for s in a.splits), "KD targets must come from train splits only"
    dev = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    from transformers import AutoFeatureExtractor
    fx = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    tok = CharTok(s["chars"][2:])
    model = load_model(len(tok.itos), "cpu")
    model.load_state_dict(s["model"])
    model = model.to(dev).eval()
    cap = {}
    model.lm_head.register_forward_hook(lambda m, i, o: cap.__setitem__("h", i[0]))
    rows = [r for r in read_manifest(Path(a.cache) / "manifest.jsonl") if r["split"] in a.splits and 0.5 <= r["dur"] <= 20]
    if a.limit:
        rows = rows[: a.limit]
    store = ShardStore(a.cache)
    ds = ASRDataset(rows, store, None, train=False)  # clean audio, no augmentation
    sampler = BucketBatchSampler([r["dur"] for r in rows], a.bs_sec, shuffle=False, max_bs=128)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    items, buf_h, buf_l, nfr, shard, t0, done = {}, [], [], 0, 0, time.time(), 0

    def flush():
        nonlocal buf_h, buf_l, nfr, shard
        if not buf_h:
            return
        np.save(out / f"kd_h_{shard}.npy", np.concatenate(buf_h)); np.save(out / f"kd_lp_{shard}.npy", np.concatenate(buf_l))
        buf_h, buf_l, nfr, shard = [], [], 0, shard + 1

    D = V = None
    with torch.no_grad():
        for b in torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=6):
            f, m = batch_inputs(fx, b, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = model(input_features=f, attention_mask=m).logits
            h = cap["h"].float()
            lp = torch.log_softmax(lg.float(), -1).clamp(min=-30.0)
            try:
                ol = model._get_feat_extract_output_lengths(m.sum(-1)).tolist()
            except Exception:  # noqa: BLE001
                ol = [h.size(1)] * h.size(0)
            D, V = h.size(-1), lp.size(-1)
            for i, k in enumerate(b["ids"]):
                n = min(int(ol[i]), h.size(1))
                items[k] = [shard, nfr, n]
                buf_h.append(h[i, :n].half().cpu().numpy()); buf_l.append(lp[i, :n].half().cpu().numpy())
                nfr += n
            done += len(b["ids"])
            if nfr >= a.shard_frames:
                flush()
            if done % 2000 < len(b["ids"]):
                print(f"[kd] {done}/{len(rows)} clips {(time.time()-t0)/60:.1f} min", flush=True)
    flush()
    json.dump({"D": D, "V": V, "items": items, "chars": tok.itos, "teacher_step": s.get("step"), "teacher_dev_wer": s.get("dev_wer"),
               "splits": a.splits}, open(out / "kd_index.json", "w"), ensure_ascii=False)
    print(f"[kd] DONE {done} clips -> {out}  D={D} V={V}", flush=True)


if __name__ == "__main__":
    main()
