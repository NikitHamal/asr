"""Teacher distillation for Shrota students (vocabulary-independent, frame-aligned at 25 Hz).

The w2v-BERT-2.0 teacher (char CTC, adapter => 40 ms frames) is run once, offline, on the *clean* training audio
(`scripts/extract_teacher_feats.py`).  For every clip we store

  * hidden : last adapter states that feed the CTC head  (n, 1024) fp16
  * logp   : teacher char-CTC log-posteriors            (n, Vc)   fp16

The student (any tokenizer / any depth) learns, through two small *training-only* heads that are never exported:

  * L_h  = 1 - cos( W_h . student_hidden , teacher_hidden )          (representation KD)
  * L_lp = T^2 . KL( softmax(teacher_logp / T) || softmax(W_c . student_hidden / T) )   (temperature-scaled soft-logit KD)

Teacher frames are resampled to the student's output length per utterance, so speed perturbation (which changes the
utterance length) stays aligned.  Spikes of CTC posteriors are preserved with nearest-neighbour resampling.
SpecAugment / noise only hit the student's input -> teacher acts as a clean "denoised" target (noisy-student style).
Tests / dev audio are never used.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shrota3.data import ASRDataset, collate


class KDStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        idx = json.load(open(self.root / "kd_index.json"))
        self.D, self.V, self.items = idx["D"], idx["V"], idx["items"]  # id -> [shard, off, n]
        self._m: dict = {}

    def __contains__(self, k):
        return k in self.items

    def _mm(self, name):
        a = self._m.get(name)
        if a is None:
            a = self._m[name] = np.load(self.root / name, mmap_mode="r")
        return a

    def get(self, k):
        sh, off, n = self.items[k]
        h = torch.from_numpy(np.asarray(self._mm(f"kd_h_{sh}.npy")[off:off + n]).copy())
        lp = torch.from_numpy(np.asarray(self._mm(f"kd_lp_{sh}.npy")[off:off + n]).copy())
        return h, lp


class KDDataset(ASRDataset):
    def __init__(self, rows, store, tok, kd: KDStore, **kw):
        super().__init__(rows, store, tok, **kw)
        self.kd = kd

    def __getitem__(self, i):
        d = super().__getitem__(i)
        k = self.rows[i]["id"]
        if k in self.kd:
            d["kd_h"], d["kd_lp"] = self.kd.get(k)
            d["kd_ok"] = True
        else:  # clip without teacher targets (e.g. IndicVoices gold-label audio): CTC-only, KD masked out
            d["kd_h"] = torch.zeros(1, self.kd.D, dtype=torch.float16)
            d["kd_lp"] = torch.zeros(1, self.kd.V, dtype=torch.float16)
            d["kd_ok"] = False
        return d


def _pad_list(xs):
    """list of (m_i, C) -> (B, Mmax, C) zero-padded (same dtype) + lengths (B,)."""
    m = torch.tensor([x.size(0) for x in xs])
    out = xs[0].new_zeros(len(xs), int(m.max()), xs[0].size(1))
    for i, x in enumerate(xs):
        out[i, : x.size(0)] = x
    return out, m


def collate_kd(batch):
    out = collate(batch)
    out["kd_h"], out["kd_m"] = _pad_list([b["kd_h"] for b in batch])   # padded once in the DataLoader worker
    out["kd_lp"], _ = _pad_list([b["kd_lp"] for b in batch])
    out["kd_ok"] = torch.tensor([bool(b["kd_ok"]) for b in batch])
    return out


class KDHeads(nn.Module):
    """Training-only projection heads (kept out of the exported model)."""

    def __init__(self, d_student: int, d_teacher: int, v_teacher: int):
        super().__init__()
        self.h = nn.Linear(d_student, d_teacher)
        self.c = nn.Linear(d_student, v_teacher)


def _resample(x: torch.Tensor, n: int, mode: str) -> torch.Tensor:
    """x (m, C) -> (n, C) along time."""
    if x.size(0) == n:
        return x
    y = x.t()[None]
    y = F.interpolate(y, size=n, mode=mode, **({"align_corners": False} if mode == "linear" else {}))
    return y[0].t()


def _src_index(olens: torch.Tensor, m: torch.Tensor, nmax: int, mode: str):
    """Vectorised equivalent of F.interpolate(size=olens[i]) along time for every utterance of a padded batch.
    Returns (i0, i1, lam) each (B, nmax); for 'nearest' i1 = i0 and lam = 0."""
    j = torch.arange(nmax, device=olens.device, dtype=torch.float32)[None, :]
    scale = m[:, None].float() / olens[:, None].float().clamp(min=1)
    mm1 = (m[:, None] - 1).clamp(min=0)
    if mode == "nearest":
        i0 = torch.minimum(torch.floor(j * scale).long(), mm1)
        return i0, i0, torch.zeros_like(scale.expand(-1, nmax))
    src = ((j + 0.5) * scale - 0.5).clamp(min=0)
    i0 = torch.minimum(torch.floor(src).long(), mm1)
    i1 = torch.minimum(i0 + 1, mm1)
    return i0, i1, (src - i0.float()).clamp(0, 1)


def kd_loss(hidden: torch.Tensor, olens: torch.Tensor, heads: KDHeads, t_h, t_lp,
            T: float = 2.0, w_h: float = 0.5, w_lp: float = 0.5, t_m: torch.Tensor | None = None, ok: torch.Tensor | None = None):
    """hidden (B,T',d) student last encoder states; returns (weighted loss, parts dict).
    t_h / t_lp: either lists of (m_i, C) tensors or batch-padded (B, M, C) tensors (+ t_m lengths, from collate_kd).
    Resampling of teacher frames to the student's length is fully batched (no per-utterance python / tiny GPU ops)."""
    dev = hidden.device
    if isinstance(t_h, (list, tuple)):
        t_h, t_m = _pad_list(list(t_h))
        t_lp, _ = _pad_list(list(t_lp))
    t_h, t_lp, t_m = t_h.to(dev, non_blocking=True), t_lp.to(dev, non_blocking=True), t_m.to(dev)
    nmax = hidden.size(1)
    valid = torch.arange(nmax, device=dev)[None, :] < olens[:, None]
    if ok is not None:
        valid = valid & ok.to(dev)[:, None]
        if not bool(valid.any()):
            return hidden.sum() * 0.0, {"kd_h": 0.0, "kd_lp": 0.0}
    bi, jj = valid.nonzero(as_tuple=True)                       # row-major == hidden[valid] order
    i0, i1, lam = _src_index(olens, t_m, nmax, "linear")
    a0, a1, lm = i0[bi, jj], i1[bi, jj], lam[bi, jj][:, None]
    th = t_h[bi, a0].float() * (1 - lm) + t_h[bi, a1].float() * lm
    n0, _, _ = _src_index(olens, t_m, nmax, "nearest")
    tl = t_lp[bi, n0[bi, jj]].float()
    s = hidden[valid]  # (N,d)
    ph = heads.h(s).float()
    l_h = (1.0 - F.cosine_similarity(ph, th, dim=-1)).mean()
    sc = heads.c(s).float() / T
    pt = F.softmax(tl / T, -1)
    l_lp = F.kl_div(F.log_softmax(sc, -1), pt, reduction="batchmean") * (T * T)
    return w_h * l_h + w_lp * l_lp, {"kd_h": float(l_h), "kd_lp": float(l_lp)}
