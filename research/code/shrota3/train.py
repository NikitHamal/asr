#!/usr/bin/env python3
"""Shrota v3 trainer. One file, resumable, SIGTERM-safe, GPU or CPU.

    python -m shrota3.train --config configs/base.json --out /work/runs/base
    python -m shrota3.train --config configs/tiny.json --out runs/cpu --device cpu --max-steps 200 --smoke

Features: bf16 autocast, per-sample SpecAugment + waveform speed/gain/noise/babble aug, dynamic-chunk
training (offline + streaming from one model), EMA, warmup+cosine LR, atomic checkpoints every N steps with
exact (epoch, batch) resume, JSONL live metrics, throttled background sync of checkpoints to the HF Hub.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from shrota.features import LogMelExtractor
from shrota3 import metrics
from shrota3.data import ASRDataset, BucketBatchSampler, ShardStore, collate, read_manifest, spec_augment
from shrota3.model import ShrotaCTC, make_config, ModelConfig, sub_lens
from shrota3.tokenizer import SpmTokenizer
from shrota3.decode import greedy
from shrota3.kd import KDDataset, KDHeads, KDStore, collate_kd, kd_loss

DEFAULTS = dict(
    preset="base", vocab=512, data_root="/work/shrota3/cache", manifest="/work/shrota3/cache/manifest.jsonl",
    spm="/work/shrota3/cache/spm512.model", cmvn="/work/shrota3/cache/cmvn.json",
    train_splits=["train"], dev_splits=["dev_slr54", "dev_fleurs"], dev_max=600,
    max_batch_sec=800.0, max_bs=256, min_dur=0.5, max_dur=20.0, num_workers=8,
    lr=1.5e-3, min_lr=1e-5, warmup=4000, max_steps=120000, wd=1e-3, clip=1.0, betas=[0.9, 0.98],
    ema=0.999, bf16=True, spec_aug=True, chunk_probs={"0": 0.5, "4": 0.15, "8": 0.2, "16": 0.15},
    eval_every=2000, ckpt_every=500, log_every=50, seed=1, hf_repo=None, hf_sync_min=20, model_over={}, overfit_n=0,
    sortagrad=True, aug_start=1500, chunk_start=2000, hf_private=False, topk=3,
    kd_dir=None, kd_partial=False, init_ckpt=None, kd_T=2.0, kd_w_h=0.5, kd_w_lp=0.5,  # teacher distillation (shrota3/kd.py); off unless kd_dir is set
)


def lr_at(c, step):
    if step < c["warmup"]:
        return c["lr"] * (step + 1) / c["warmup"]
    p = min(1.0, (step - c["warmup"]) / max(1, c["max_steps"] - c["warmup"]))
    return c["min_lr"] + 0.5 * (c["lr"] - c["min_lr"]) * (1 + math.cos(math.pi * p))


class HFSync:
    """Throttled background uploader. Never blocks training; never logs the token."""

    def __init__(self, repo, run, out: Path, every_min, private=False):
        self.repo, self.run, self.out, self.every, self.t, self.th = repo, run, out, every_min * 60, 0.0, None
        self.ok = bool(repo)
        if self.ok:
            try:
                from huggingface_hub import HfApi
                self.api = HfApi(token=os.environ.get("HF_TOKEN") or (open("/tmp/hf_token").read().strip() if os.path.exists("/tmp/hf_token") else None))
                self.api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
            except Exception as e:  # noqa: BLE001
                print(f"[hf] disabled: {type(e).__name__}", flush=True)
                self.ok = False

    def _push(self, files):
        for f in files:
            p = self.out / f
            if p.exists():
                try:
                    self.api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{self.run}/{f}", repo_id=self.repo, repo_type="model")
                except Exception as e:  # noqa: BLE001
                    print(f"[hf] upload {f} failed: {type(e).__name__}", flush=True)

    def maybe(self, force=False, files=("ema.pt", "best.pt", "last.pt", "metrics.jsonl", "config.json")):
        if not self.ok or (not force and time.time() - self.t < self.every) or (self.th and self.th.is_alive() and not force):
            return
        if self.th and self.th.is_alive():
            self.th.join()
        self.t = time.time()
        self.th = threading.Thread(target=self._push, args=(files,), daemon=True)
        self.th.start()
        if force:
            self.th.join()

    def pull(self, name="last.pt"):
        if not self.ok:
            return None
        try:
            from huggingface_hub import hf_hub_download
            return hf_hub_download(self.repo, f"{self.run}/{name}", repo_type="model", token=self.api.token, local_dir=str(self.out / "_hf"))
        except Exception:  # noqa: BLE001
            return None


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, fe, tok, rows, store, device, chunk=0, bs_sec=400.0, bf16=False):
    model.eval()
    rows = sorted(rows, key=lambda r: r["n"])
    ds = ASRDataset(rows, store, tok=None, train=False)
    refs, hyps, i = [], [], 0
    nb_n = nb_d = 0
    while i < len(rows):
        j, mx = i, 0
        while j < len(rows) and max(mx, rows[j]["n"] / 16000) * (j - i + 1) <= bs_sec:
            mx = max(mx, rows[j]["n"] / 16000)
            j += 1
        j = max(j, i + 1)
        b = collate([ds[k] for k in range(i, j)])
        w, wl = b["wave"].to(device), b["wave_lens"].to(device)
        feats = fe(w)
        fl = wl // 160
        feats = feats[:, : int(fl.max())]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            lp, ol = model.log_probs(feats, fl, chunk=chunk)
        lp = lp.cpu().numpy()
        am = lp.argmax(-1)
        for k in range(len(am)):
            v = am[k, : int(ol[k])]
            nb_n += int((v != 0).sum()); nb_d += len(v)
        for k, t in enumerate(b["texts"]):
            refs.append(t)
            hyps.append(greedy(lp[k, : int(ol[k])], tok))
        i = j
    sc = metrics.score(refs, hyps)
    sc["nonblank_rate"] = round(nb_n / max(1, nb_d), 4)
    return sc, list(zip(refs[:3], hyps[:3]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--resume", default="auto", choices=["auto", "none", "hf"])
    ap.add_argument("--smoke", action="store_true", help="tiny eval subsets, frequent logging")
    ap.add_argument("--set", nargs="*", default=[], help="key=json_value overrides")
    a = ap.parse_args(argv)

    c = copy.deepcopy(DEFAULTS)
    if a.config:
        c.update(json.load(open(a.config)))
    for kv in a.set:
        k, v = kv.split("=", 1)
        c[k] = json.loads(v)
    if a.max_steps:
        c["max_steps"] = a.max_steps
    if a.smoke:
        c.update(dev_max=64, eval_every=min(c["eval_every"], 100), log_every=10, ckpt_every=50, num_workers=min(c["num_workers"], 4))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(c, open(out / "config.json", "w"), indent=1)
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device))
    torch.manual_seed(c["seed"]); random.seed(c["seed"]); np.random.seed(c["seed"])
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok = SpmTokenizer(c["spm"])
    rows = read_manifest(c["manifest"])
    store = ShardStore(c["data_root"])
    train_rows = [r for r in rows if r["split"] in c["train_splits"] and c["min_dur"] <= r["dur"] <= c["max_dur"]]
    dev_rows = {s: [r for r in rows if r["split"] == s][: c["dev_max"]] for s in c["dev_splits"]}
    if c["overfit_n"]:  # debug: memorise N clips, evaluate on the same clips (proves the pipeline can learn)
        train_rows = sorted(train_rows, key=lambda r: r["dur"])[: c["overfit_n"]]
        dev_rows = {"overfit": list(train_rows)}
    print(f"[data] train={len(train_rows):,} clips {sum(r['dur'] for r in train_rows)/3600:.1f} h | dev=" +
          ", ".join(f"{k}:{len(v)}" for k, v in dev_rows.items()), flush=True)

    fe = LogMelExtractor().to(dev)
    if c["cmvn"] and os.path.exists(c["cmvn"]):
        st = json.load(open(c["cmvn"]))
        fe.set_cmvn(torch.tensor(st["mean"]), torch.tensor(st["std"]))
    fe.eval()

    cfg = make_config(c["preset"], vocab_size=tok.vocab_size, **c["model_over"])
    model = ShrotaCTC(cfg).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in n or n.endswith(".n.weight") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": c["wd"]}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=c["lr"], betas=tuple(c["betas"]), fused=(dev.type == "cuda"))
    print(f"[model] {c['preset']} {model.n_params()/1e6:.2f} M params | device={dev}", flush=True)
    kd_store = kd_heads = None
    if c.get("kd_dir"):
        kd_store = KDStore(c["kd_dir"])
        n0 = len(train_rows)
        if not c.get("kd_partial"):
            train_rows = [r for r in train_rows if r["id"] in kd_store]
        kd_heads = KDHeads(cfg.d_model, kd_store.D, kd_store.V).to(dev)
        opt.add_param_group({"params": list(kd_heads.parameters()), "weight_decay": c["wd"]})
        model.keep_hidden = True
        print(f"[kd] teacher targets for {len(train_rows):,}/{n0:,} train clips | T={c['kd_T']} w_h={c['kd_w_h']} w_lp={c['kd_w_lp']}", flush=True)

    sync = HFSync(c["hf_repo"], out.name, out, c["hf_sync_min"], private=c.get("hf_private", False))
    step = epoch = bidx = 0
    best = 1e9
    ck = out / "last.pt"
    if a.resume == "hf" and not ck.exists():
        pulled = sync.pull()
        if pulled:
            ck = Path(pulled)
    s = {}
    if a.resume != "none" and ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        step, epoch, bidx, best = s["step"], s["epoch"], s["bidx"], s.get("best", 1e9)
        print(f"[resume] step={step} epoch={epoch} batch={bidx} best={best}", flush=True)

    if not s and c.get("init_ckpt"):
        _s = torch.load(c["init_ckpt"], map_location=dev, weights_only=False)
        _w = _s["ema"] if "ema" in _s else _s["model"]
        model.load_state_dict(_w); ema.load_state_dict(_w)
        if kd_heads is not None and "kd" in _s:
            try:
                kd_heads.load_state_dict(_s["kd"])
            except Exception as e:  # noqa: BLE001
                print("[init] kd heads not loaded:", e, flush=True)
        print(f"[init] weights from {c['init_ckpt']} (EMA)", flush=True)
    if kd_store is not None:
        ds = KDDataset(train_rows, store, tok, kd_store, train=True)
        if "kd" in s:
            kd_heads.load_state_dict(s["kd"])
    else:
        ds = ASRDataset(train_rows, store, tok, train=True)
    sampler = BucketBatchSampler([r["dur"] for r in train_rows], c["max_batch_sec"], True, c["seed"], c["max_bs"], c["sortagrad"])
    chunks = [int(k) for k in c["chunk_probs"]]
    cprobs = [c["chunk_probs"][str(k)] for k in chunks]
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    mlog = open(out / "metrics.jsonl", "a", buffering=1)

    def log(d):
        d["t"] = round(time.time(), 1)
        mlog.write(json.dumps(d, ensure_ascii=False) + "\n")

    def save(final=False):
        atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                     "epoch": epoch, "bidx": bidx, "best": best, "model_cfg": cfg.to_dict(), "cfg": c,
                     **({"kd": kd_heads.state_dict()} if kd_heads is not None else {})}, out / "last.pt")
        atomic_save({"ema": ema.state_dict(), "model_cfg": cfg.to_dict(), "step": step}, out / "ema.pt")
        sync.maybe(force=final)

    def run_eval():
        nonlocal best
        res, tot = {}, 0.0
        for name, rr in dev_rows.items():
            if not rr:
                continue
            m_full, samp = evaluate(ema, fe, tok, rr, store, dev, 0, bf16=c["bf16"])
            m_str, _ = evaluate(ema, fe, tok, rr[:200], store, dev, 8, bf16=c["bf16"])
            res[name] = {"full": m_full, "stream320ms": m_str}
            tot += m_full["wer"]
            print(f"[eval step={step}] {name}: nonblank {m_full['nonblank_rate']} WER {m_full['wer']} CER {m_full['cer']} lenient {m_full['wer_lenient']} | "
                  f"stream(320ms) WER {m_str['wer']} | e.g. REF {samp[0][0]} | HYP {samp[0][1]}", flush=True)
        score = tot / max(1, len(res))
        log({"step": step, "eval": res, "dev_wer": score})
        if score < best:
            best = score
            atomic_save({"ema": ema.state_dict(), "model_cfg": cfg.to_dict(), "step": step, "dev_wer": score}, out / "best.pt")
        # rolling top-K local checkpoints (never lose progress)
        tk = out / "topk"; tk.mkdir(exist_ok=True)
        atomic_save({"ema": ema.state_dict(), "model_cfg": cfg.to_dict(), "step": step, "dev_wer": score}, tk / f"ema_s{step:07d}_w{score:06.2f}.pt")
        files = sorted(tk.glob("ema_s*_w*.pt"), key=lambda q: float(q.stem.split("_w")[1]))
        for q in files[c["topk"]:]:
            q.unlink()
            print(f"[eval] new best dev WER {score:.2f} @ {step}", flush=True)

    t0, seen_sec = time.time(), 0.0
    model.train()
    while step < c["max_steps"] and not stop["flag"]:
        sampler.set_epoch(epoch, bidx)
        dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=collate_kd if kd_store is not None else collate, num_workers=c["num_workers"],
                                         prefetch_factor=4 if c["num_workers"] else None, pin_memory=dev.type == "cuda")
        for b in dl:
            if step >= c["max_steps"] or stop["flag"]:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(c, step)
            w, wl = b["wave"].to(dev, non_blocking=True), b["wave_lens"].to(dev)
            with torch.no_grad():
                feats = fe(w)
                fl = wl // 160
                feats = feats[:, : int(fl.max())]
                if c["spec_aug"] and step >= c["aug_start"]:
                    feats = spec_augment(feats, fl)
            tg, tl = b["targets"].to(dev), b["target_lens"].to(dev)
            chunk = random.choices(chunks, cprobs)[0] if step >= c["chunk_start"] else 0
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=c["bf16"] and dev.type == "cuda"):
                loss, parts = model.loss(feats, fl, tg, tl, chunk=chunk)
                if kd_heads is not None:
                    kl, kparts = kd_loss(model.hidden, torch.clamp(sub_lens(fl), max=model.hidden.size(1)), kd_heads, b["kd_h"], b["kd_lp"],
                                         c["kd_T"], c["kd_w_h"], c["kd_w_lp"], t_m=b.get("kd_m"), ok=b.get("kd_ok"))
                    loss = loss + kl
                    parts = {**parts, **kparts}
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                print(f"[warn] non-finite loss at step {step}; skipped", flush=True)
                bidx += 1
                continue
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + (list(kd_heads.parameters()) if kd_heads is not None else []), c["clip"])
            opt.step()
            step += 1
            bidx += 1
            seen_sec += float(wl.sum()) / 16000
            d = min(c["ema"], (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_mul_(list(ema.parameters()), d)
                torch._foreach_add_(list(ema.parameters()), list(model.parameters()), alpha=1 - d)
            if step % c["log_every"] == 0:
                el = time.time() - t0
                rec = {"step": step, "epoch": epoch, "loss": round(float(loss), 4), **{k: round(v, 4) for k, v in parts.items()},
                       "gnorm": round(float(gn), 3), "lr": round(lr_at(c, step), 7), "chunk": chunk,
                       "audio_h_per_h": round(seen_sec / max(el, 1e-6), 1), "bs": len(b["ids"])}
                log(rec)
                print("[train] " + " ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
            if step % c["ckpt_every"] == 0:
                save()
            if step % c["eval_every"] == 0:
                run_eval()
                model.train()
        else:
            epoch += 1
            bidx = 0
            continue
        if stop["flag"]:
            break
    run_eval()
    save(final=True)
    print(f"[done] step={step} best_dev_wer={best:.2f} elapsed={(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
