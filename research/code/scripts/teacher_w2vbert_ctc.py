#!/usr/bin/env python3
"""Stage A — high-accuracy Nepali CTC *teacher*: fine-tune facebook/w2v-bert-2.0 (600M, pre-trained on 4.5 M h,
143 languages incl. Nepali) on the leak-free v3 manifest.  The teacher (a) sets the accuracy ceiling we report
honestly next to the edge models and (b) produces pseudo-labels / confidences for Stage C (see plan/).

    python scripts/teacher_w2vbert_ctc.py train --out /work/runs/teacher --max-steps 12000   # GPU
    python scripts/teacher_w2vbert_ctc.py eval  --ckpt /work/runs/teacher/best.pt
    python scripts/teacher_w2vbert_ctc.py train --out /tmp/t --device cpu --smoke             # 2-step CPU proof

Recipe = HF reference recipe for w2v-BERT 2.0 CTC (adapter, no dropout, lr 5e-5, 500 warm-up) with our
length-bucketed sampler, per-utterance speed/noise augmentation and bf16.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from shrota3 import metrics
from shrota3.data import ASRDataset, BucketBatchSampler, ShardStore, read_manifest
from shrota3.text import normalize_asr


class CharTok:
    """pad/blank=0, '|'=1 (space), then every Devanagari/Latin char seen in train text."""

    def __init__(self, chars):
        self.itos = ["<pad>", "|"] + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, texts):
        return cls(sorted({c for t in texts for c in t if c != " "}))

    def encode(self, t):
        return [self.stoi.get(c, 1) if c != " " else 1 for c in normalize_asr(t)]

    def decode(self, ids):
        out, prev = [], -1
        for i in ids:
            if i != prev and i != 0:
                out.append(" " if i == 1 else self.itos[i])
            prev = i
        return " ".join("".join(out).split())


def load_model(vocab, device, name="facebook/w2v-bert-2.0", mask_time_prob=0.0, mask_time_length=10,
               num_hidden_layers=None):
    from transformers import Wav2Vec2BertForCTC
    over = {} if num_hidden_layers is None else {"num_hidden_layers": int(num_hidden_layers)}
    return Wav2Vec2BertForCTC.from_pretrained(
        name, vocab_size=vocab, pad_token_id=0, ctc_loss_reduction="mean", ctc_zero_infinity=True, add_adapter=True,
        attention_dropout=0.0, hidden_dropout=0.0, feat_proj_dropout=0.0, mask_time_prob=mask_time_prob,
        mask_time_length=mask_time_length, layerdrop=0.0, **over).to(device)


def batch_inputs(fx, b, device):
    waves = [b["wave"][i, : int(l)].numpy() for i, l in enumerate(b["wave_lens"])]
    if hasattr(fx, "win"):          # GPU front-end (shrota3/w2v_fbank.py): ~55x faster than the HF CPU extractor
        return fx(waves)
    x = fx(waves, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
    return x["input_features"].to(device), x["attention_mask"].to(device)


@torch.no_grad()
def evaluate(model, fx, tok, rows, store, device, bs_sec=300.0):
    model.eval()
    rows = sorted(rows, key=lambda r: r["n"])
    ds = ASRDataset(rows, store, None, train=False)
    refs, hyps, i = [], [], 0
    from shrota3.data import collate
    while i < len(rows):
        j, mx = i, 0
        while j < len(rows) and max(mx, rows[j]["n"] / 16000) * (j - i + 1) <= bs_sec:
            mx = max(mx, rows[j]["n"] / 16000); j += 1
        j = max(j, i + 1)
        b = collate([ds[k] for k in range(i, j)])
        f, m = batch_inputs(fx, b, device)
        lg = model(input_features=f, attention_mask=m).logits.argmax(-1).cpu().tolist()
        hyps += [tok.decode(x) for x in lg]
        refs += b["texts"]
        i = j
    return metrics.score(refs, hyps)


def save_ck(obj, path):
    """atomic save: never leaves a half-written checkpoint for the HF sync daemon / a restart."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--cache", default="/work/shrota3/cache")
    ap.add_argument("--manifest", default=None, help="defaults to <cache>/manifest.jsonl")
    ap.add_argument("--train-splits", nargs="+", default=["train"])
    ap.add_argument("--dev-splits", nargs="+", default=["dev_slr54", "dev_fleurs"])
    ap.add_argument("--eval-splits", nargs="+", default=["test_slr54", "test_fleurs", "test_cv17", "test_iv"])
    ap.add_argument("--out", default="/work/runs/teacher")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--init", default=None, help="initialize a new fine-tune from an existing teacher checkpoint")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-batch-sec", type=float, default=400.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--dev-max", type=int, default=400)
    ap.add_argument("--mask-time-prob", type=float, default=0.0)
    ap.add_argument("--mask-time-length", type=int, default=10)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt (weights+step; fresh optimizer) if it exists")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--hf-repo", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    from transformers import AutoFeatureExtractor
    fx = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    if dev.type == "cuda" and os.environ.get("GPU_FBANK", "1") == "1":
        from shrota3.w2v_fbank import GPUFbank
        fx = GPUFbank(fx, dev)
    rows = read_manifest(a.manifest or (Path(a.cache) / "manifest.jsonl"))
    store = ShardStore(a.cache)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    train = [r for r in rows if r["split"] in a.train_splits and 0.5 <= r["dur"] <= 20]
    if a.smoke:
        train = sorted(train, key=lambda r: r["dur"])[:16]
        a.max_steps, a.dev_max, a.max_batch_sec, a.eval_every = 2, 16, 60.0, 2
    tok_path = out / "chars.json"
    init_s = torch.load(a.init, map_location="cpu", weights_only=False) if (a.mode == "train" and a.init) else None
    if a.mode == "eval":
        s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        tok = CharTok(s["chars"][2:])
    elif tok_path.exists():
        tok = CharTok(json.load(open(tok_path))[2:])
    elif init_s is not None:
        tok = CharTok(init_s["chars"][2:]); json.dump(tok.itos, open(tok_path, "w"), ensure_ascii=False)
    else:
        tok = CharTok.build([r["text"] for r in train]); json.dump(tok.itos, open(tok_path, "w"), ensure_ascii=False)
    model_n_layers = (s if a.mode == "eval" else (init_s or {})).get("n_layers")
    model = load_model(len(tok.itos), dev, mask_time_prob=a.mask_time_prob, mask_time_length=a.mask_time_length,
                       num_hidden_layers=model_n_layers)
    if init_s is not None:
        _r = model.load_state_dict(init_s["model"], strict=False)
        assert all("masked_spec_embed" in k for k in _r.missing_keys) and not _r.unexpected_keys, _r
        print(f"[teacher] initialized from {a.init} step={init_s.get('step')} layers={model_n_layers or 24}", flush=True)
    if a.mode == "eval":
        model.load_state_dict(s["model"])
        res = {sp: evaluate(model, fx, tok, [r for r in rows if r["split"] == sp], store, dev)
               for sp in a.eval_splits if any(r["split"] == sp for r in rows)}
        print(json.dumps(res, indent=1, ensure_ascii=False)); json.dump(res, open(out / "teacher_test.json", "w"), indent=1)
        return
    devs = {sp: [r for r in rows if r["split"] == sp][: a.dev_max] for sp in a.dev_splits}
    devs = {k: v for k, v in devs.items() if v}
    if a.smoke:
        devs = {"overfit": train}
    ds = ASRDataset(train, store, tok, train=True)
    sampler = BucketBatchSampler([r["dur"] for r in train], a.max_batch_sec, True, 1, 128)
    from shrota3.data import collate
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.0)
    model.freeze_feature_encoder() if hasattr(model, "freeze_feature_encoder") else None
    step, epoch, best, t0 = 0, 0, 1e9, time.time()
    if a.resume and a.mode == "train" and (out / "last.pt").exists():
        rs = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        _r = model.load_state_dict(rs["model"], strict=False)
        assert all("masked_spec_embed" in k for k in _r.missing_keys) and not _r.unexpected_keys, _r
        step = int(rs.get("step", 0)); epoch = step
        if (out / "best.pt").exists():
            best = float(torch.load(out / "best.pt", map_location="cpu", weights_only=False).get("dev_wer", 1e9))
        del rs
        print(f"[teacher] RESUMED from {out/'last.pt'} step={step} best_dev_wer={best:.2f}", flush=True)
    while step < a.max_steps:
        sampler.set_epoch(epoch)
        for b in torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=0 if a.smoke else 6):
            lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * step / a.max_steps)) if step >= a.warmup else 1.0)
            for g in opt.param_groups:
                g["lr"] = lr
            f, m = batch_inputs(fx, b, dev)
            lab = torch.full((len(b["ids"]), int(b["target_lens"].max())), -100, dtype=torch.long)
            off = 0
            for i, n in enumerate(b["target_lens"].tolist()):
                lab[i, :n] = b["targets"][off: off + n]; off += n
            model.train()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = model(input_features=f, attention_mask=m, labels=lab.to(dev)).loss
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
            if step % 10 == 0 or a.smoke:
                print(f"[teacher] step={step} loss={float(loss):.4f} gnorm={float(gn):.2f} lr={lr:.2e} bs={len(b['ids'])} {(time.time()-t0)/60:.1f}min", flush=True)
            if step % 500 == 0 and step % a.eval_every:
                save_ck({"model": model.state_dict(), "chars": tok.itos, "step": step, "n_layers": model.config.num_hidden_layers}, out / "last.pt")
            if step % a.eval_every == 0 or step >= a.max_steps:
                res = {k: evaluate(model, fx, tok, v, store, dev) for k, v in devs.items()}
                sc = float(np.mean([v["wer"] for v in res.values()]))
                print(f"[teacher eval step={step}] {json.dumps(res, ensure_ascii=False)}", flush=True)
                save_ck({"model": model.state_dict(), "chars": tok.itos, "step": step,
                                 "n_layers": model.config.num_hidden_layers}, out / "last.pt")
                if sc < best:
                    best = sc; save_ck({"model": model.state_dict(), "chars": tok.itos, "step": step, "dev_wer": sc,
                                           "n_layers": model.config.num_hidden_layers}, out / "best.pt")
            if step >= a.max_steps:
                break
        epoch += 1
    print(f"[teacher done] step={step} best_dev_wer={best:.2f}", flush=True)


if __name__ == "__main__":
    main()
