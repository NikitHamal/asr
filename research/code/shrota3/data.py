"""Data layer: sharded int16 waveform store + manifest, bucket sampler, augmentation, SpecAugment.

Manifest (jsonl, one row per clip): id, shard, off, n (samples @16 kHz), spk, dom, split, text (raw), dur.
Shards are plain `.npy` int16 arrays (memory-mapped).  Features are computed on the accelerator.
"""
from __future__ import annotations
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SR = 16000


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class ShardStore:
    def __init__(self, root: str | Path):
        self.root, self._m = Path(root), {}

    def wave(self, shard: str, off: int, n: int) -> np.ndarray:
        a = self._m.get(shard)
        if a is None:
            a = self._m[shard] = np.load(self.root / shard, mmap_mode="r")
        return np.asarray(a[off:off + n])


class ASRDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], store: ShardStore, tok, train: bool, speeds=(0.9, 1.0, 1.1),
                 noise_p: float = 0.3, babble_p: float = 0.15):
        self.rows, self.store, self.tok, self.train = rows, store, tok, train
        self.speeds, self.noise_p, self.babble_p = speeds, noise_p, babble_p
        self.ids = [None] * len(rows)

    def __len__(self):
        return len(self.rows)

    def _wave(self, r) -> torch.Tensor:
        return torch.from_numpy(self.store.wave(r["shard"], r["off"], r["n"]).astype(np.float32) / 32768.0)

    def __getitem__(self, i):
        r = self.rows[i]
        w = self._wave(r)
        if self.train:
            s = random.choice(self.speeds)
            if s != 1.0:
                w = F.interpolate(w[None, None], scale_factor=1.0 / s, mode="linear", align_corners=False)[0, 0]
            w = w * 10 ** (random.uniform(-6, 6) / 20)
            p = w.pow(2).mean().clamp(min=1e-10)
            if random.random() < self.noise_p:
                snr = random.uniform(15, 35)
                w = w + torch.randn_like(w) * (p / 10 ** (snr / 10)).sqrt()
            if random.random() < self.babble_p:
                o = self._wave(self.rows[random.randrange(len(self.rows))])
                o = o.repeat(math.ceil(len(w) / max(1, len(o))))[: len(w)] if len(o) else torch.zeros_like(w)
                po = o.pow(2).mean().clamp(min=1e-10)
                snr = random.uniform(10, 25)
                w = w + o * (p / (po * 10 ** (snr / 10))).sqrt()
            w = w.clamp(-1, 1)
        ids = self.tok.encode(r["text"]) if self.tok is not None else []
        return {"wave": w, "ids": torch.tensor(ids, dtype=torch.long), "id": r["id"], "text": r["text"]}


def collate(batch: list[dict]) -> dict:
    lens = torch.tensor([len(b["wave"]) for b in batch])
    wave = torch.zeros(len(batch), int(lens.max()))
    for i, b in enumerate(batch):
        wave[i, : len(b["wave"])] = b["wave"]
    tl = torch.tensor([len(b["ids"]) for b in batch])
    tg = torch.cat([b["ids"] for b in batch]) if tl.sum() > 0 else torch.zeros(0, dtype=torch.long)
    return {"wave": wave, "wave_lens": lens, "targets": tg, "target_lens": tl,
            "ids": [b["id"] for b in batch], "texts": [b["text"] for b in batch]}


class BucketBatchSampler:
    """Length-bucketed batches capped by total padded seconds; deterministic per (seed, epoch)."""

    def __init__(self, durs: list[float], max_sec: float, shuffle: bool = True, seed: int = 0, max_bs: int = 512,
                 sortagrad: bool = False):
        self.durs, self.max_sec, self.shuffle, self.seed, self.max_bs = durs, max_sec, shuffle, seed, max_bs
        self.sortagrad = sortagrad  # epoch 0: batches short -> long (curriculum), breaks the all-blank CTC plateau faster
        self.epoch = 0
        self.start_batch = 0

    def set_epoch(self, e: int, start_batch: int = 0):
        self.epoch, self.start_batch = e, start_batch

    def batches(self) -> list[list[int]]:
        rng = random.Random(self.seed * 1000003 + self.epoch)
        order = sorted(range(len(self.durs)), key=lambda i: self.durs[i] + (rng.random() * 0.5 if self.shuffle else 0))
        out, cur, mx = [], [], 0.0
        for i in order:
            d = self.durs[i]
            if cur and (max(mx, d) * (len(cur) + 1) > self.max_sec or len(cur) >= self.max_bs):
                out.append(cur)
                cur, mx = [], 0.0
            cur.append(i)
            mx = max(mx, d)
        if cur:
            out.append(cur)
        if self.shuffle and not (self.sortagrad and self.epoch == 0):
            rng.shuffle(out)
        return out

    def __iter__(self):
        return iter(self.batches()[self.start_batch:])

    def __len__(self):
        return len(self.batches())


def spec_augment(x: torch.Tensor, lens: torch.Tensor, n_freq: int = 2, f_max: int = 27,
                 time_rate: float = 0.04, t_max_frac: float = 0.05, t_cap: int = 40) -> torch.Tensor:
    """Per-sample SpecAugment (independent masks for every utterance). x: (B,T,F), masks -> 0 (post-CMVN mean)."""
    B, T, Fq = x.shape
    dev = x.device
    # frequency masks
    fw = torch.randint(0, f_max + 1, (B, n_freq), device=dev)
    fs = (torch.rand(B, n_freq, device=dev) * (Fq - fw).clamp(min=1)).long()
    fi = torch.arange(Fq, device=dev)[None, None, :]
    fmask = ((fi >= fs[..., None]) & (fi < (fs + fw)[..., None])).any(1)  # (B,F)
    # time masks: ~time_rate masks per frame-second (>=2), width <= t_max_frac*len capped
    n_t = max(2, int(T * time_rate / 4))
    tmax = (lens.float() * t_max_frac).clamp(min=2, max=t_cap)
    tw = (torch.rand(B, n_t, device=dev) * tmax[:, None]).long()
    ts = (torch.rand(B, n_t, device=dev) * (lens[:, None] - tw).clamp(min=1)).long()
    ti = torch.arange(T, device=dev)[None, None, :]
    tmask = ((ti >= ts[..., None]) & (ti < (ts + tw)[..., None])).any(1)  # (B,T)
    return x.masked_fill(fmask[:, None, :] | tmask[:, :, None], 0.0)
