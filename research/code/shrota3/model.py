"""Shrota v3 acoustic model: Conformer-CTC, RoPE, dynamic-chunk masks, self-conditioned InterCTC.

Why this shape (see plan/ARCHITECTURE_V3.md):
  * v1/v2 used a *fully causal* encoder (no look-ahead). That alone costs ~2x WER on read speech.
    v3 trains with dynamic chunks (full context 50% of the time, chunks of 4/8/16 frames the rest) so a
    single set of weights serves offline (best accuracy) and chunked streaming.
  * Rotary positions instead of ALiBi-style learned slopes: no length extrapolation hacks.
  * Depthwise conv inside blocks is causal (left-pad), so the chunk mask is the only source of look-ahead.
  * 4x conv subsampling (40 ms frames); with a 512-piece unigram vocab frames/token stays > 2 on Nepali.
  * CTC + self-conditioned InterCTC (shared head) — cheap, ONNX-trivial, no detached/broken transducer loss.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 512
    n_mels: int = 80
    d_model: int = 256
    n_layers: int = 12
    n_heads: int = 4
    d_ff: int = 1024
    conv_kernel: int = 15
    dropout: float = 0.1
    inter_layers: tuple = (4, 8)          # 1-based layer indices that get a self-conditioned CTC head
    inter_weight: float = 0.3
    use_sdpa: bool = True                 # set False for ONNX export (manual attention)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["inter_layers"] = list(self.inter_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        d = dict(d)
        d["inter_layers"] = tuple(d.get("inter_layers", (4, 8)))
        return cls(**d)


PRESETS = {
    # edge: ~INT8 MB roughly equals millions of params
    "tiny":  dict(d_model=144, n_layers=10, n_heads=4, d_ff=576,  inter_layers=(3, 6)),
    "small": dict(d_model=192, n_layers=12, n_heads=4, d_ff=768,  inter_layers=(4, 8)),
    "base":  dict(d_model=256, n_layers=12, n_heads=4, d_ff=1024, inter_layers=(4, 8)),
    # server / teacher-grade from-scratch model (no size limit)
    "large": dict(d_model=512, n_layers=16, n_heads=8, d_ff=2048, inter_layers=(5, 10), dropout=0.1),
}


def make_config(preset: str, vocab_size: int = 512, **over) -> ModelConfig:
    return ModelConfig(vocab_size=vocab_size, **{**PRESETS[preset], **over})


def sub_lens(lens: torch.Tensor) -> torch.Tensor:
    """Output length of two (k=3, s=2, p=1) convs."""
    l1 = (lens - 1) // 2 + 1
    return (l1 - 1) // 2 + 1


def chunk_mask(T: int, chunk: int, left_chunks: int, device) -> torch.Tensor | None:
    """(T, T) bool, True = may attend. chunk<=0 -> full context."""
    if chunk <= 0:
        return None
    idx = torch.arange(T, device=device)
    ci = idx // chunk
    allowed = ci[None, :] <= ci[:, None]
    if left_chunks >= 0:
        allowed &= ci[None, :] >= (ci[:, None] - left_chunks)
    return allowed


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Subsample4x(nn.Module):
    def __init__(self, n_mels: int, d: int):
        super().__init__()
        self.c1 = nn.Conv1d(n_mels, d, 3, 2, 1)
        self.c2 = nn.Conv1d(d, d, 3, 2, 1)
        self.proj = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,T,80) -> (B,T/4,d)
        x = F.silu(self.c1(x.transpose(1, 2)))
        x = F.silu(self.c2(x)).transpose(1, 2)
        return self.norm(self.proj(x))


class FF(nn.Module):
    def __init__(self, d, dff, p):
        super().__init__()
        self.n, self.a, self.b, self.p = nn.LayerNorm(d), nn.Linear(d, dff), nn.Linear(dff, d), nn.Dropout(p)

    def forward(self, x):
        return self.p(self.b(self.p(F.silu(self.a(self.n(x))))))


class MHSA(nn.Module):
    def __init__(self, d, h, p, use_sdpa):
        super().__init__()
        assert d % h == 0 and (d // h) % 2 == 0
        self.h, self.dh, self.use_sdpa, self.p = h, d // h, use_sdpa, p
        self.n = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def forward(self, x, cos, sin, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        else:
            s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
            if mask is not None:
                s = s.masked_fill(~mask, -1e9)
            y = torch.softmax(s, -1) @ v
        return self.drop(self.o(y.transpose(1, 2).reshape(B, T, D)))


class ConvModule(nn.Module):
    def __init__(self, d, k, p):
        super().__init__()
        self.k = k
        self.n = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, groups=d)
        self.n2 = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def forward(self, x, pad):
        u, g = self.pw1(self.n(x)).chunk(2, -1)
        h = (u * torch.sigmoid(g)).masked_fill(pad.unsqueeze(-1), 0.0).transpose(1, 2)
        h = self.dw(F.pad(h, (self.k - 1, 0))).transpose(1, 2)  # causal
        return self.drop(self.pw2(F.silu(self.n2(h))))


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.ff1, self.ff2 = FF(c.d_model, c.d_ff, c.dropout), FF(c.d_model, c.d_ff, c.dropout)
        self.att = MHSA(c.d_model, c.n_heads, c.dropout, c.use_sdpa)
        self.conv = ConvModule(c.d_model, c.conv_kernel, c.dropout)
        self.out = nn.LayerNorm(c.d_model)

    def forward(self, x, cos, sin, mask, pad):
        x = x + 0.5 * self.ff1(x)
        x = x + self.att(x, cos, sin, mask)
        x = x + self.conv(x, pad)
        x = x + 0.5 * self.ff2(x)
        return self.out(x)


class ShrotaCTC(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.sub = Subsample4x(cfg.n_mels, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.sc_proj = nn.Linear(cfg.vocab_size, cfg.d_model, bias=False)  # self-conditioning
        self.drop = nn.Dropout(cfg.dropout)
        self.keep_hidden, self.hidden = False, None  # KD hook: trainer sets keep_hidden=True to read the last encoder states
        inv = 1.0 / (10000 ** (torch.arange(0, cfg.d_model // cfg.n_heads, 2).float() / (cfg.d_model // cfg.n_heads)))
        self.register_buffer("inv_freq", inv, persistent=False)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _rope(self, T: int, device, dtype):
        f = torch.outer(torch.arange(T, device=device, dtype=torch.float32), self.inv_freq.to(device))
        return f.cos().to(dtype)[None, None], f.sin().to(dtype)[None, None]

    def forward(self, feats: torch.Tensor, lens: torch.Tensor | None = None, chunk: int = 0, left_chunks: int = -1):
        """feats (B,T,80) -> logits (B,T',V), out_lens (B,), inter_logits [(B,T',V)...]"""
        B = feats.size(0)
        if lens is None:
            lens = torch.full((B,), feats.size(1), dtype=torch.long, device=feats.device)
        x = self.drop(self.sub(feats))
        T = x.size(1)
        out_lens = torch.clamp(sub_lens(lens), max=T)
        pad = torch.arange(T, device=x.device)[None, :] >= out_lens[:, None]  # (B,T) True = pad
        mask = (~pad)[:, None, None, :].expand(B, 1, T, T)
        cm = chunk_mask(T, chunk, left_chunks, x.device)
        if cm is not None:
            mask = mask & cm[None, None]
        cos, sin = self._rope(T, x.device, x.dtype)
        inter = []
        for i, blk in enumerate(self.blocks, 1):
            x = blk(x, cos, sin, mask, pad)
            if i in self.cfg.inter_layers and i < self.cfg.n_layers:
                lg = self.head(x)
                inter.append(lg)
                x = x + self.sc_proj(torch.softmax(lg.float(), -1).to(x.dtype))
        if self.keep_hidden:
            self.hidden = x
        return self.head(x), out_lens, inter

    def loss(self, feats, flens, targets, tlens, chunk: int = 0, left_chunks: int = -1):
        logits, olens, inter = self(feats, flens, chunk, left_chunks)

        def ctc(lg):
            lp = F.log_softmax(lg.float(), -1).transpose(0, 1)
            return F.ctc_loss(lp, targets, olens, tlens, blank=0, reduction="sum", zero_infinity=True) / tlens.sum().clamp(min=1)

        top = ctc(logits)
        if inter:
            ic = sum(ctc(l) for l in inter) / len(inter)
            total = (1 - self.cfg.inter_weight) * top + self.cfg.inter_weight * ic
        else:
            ic, total = torch.zeros((), device=top.device), top
        return total, {"ctc": float(top), "inter": float(ic)}

    @torch.no_grad()
    def log_probs(self, feats, lens=None, chunk: int = 0, left_chunks: int = -1):
        logits, olens, _ = self(feats, lens, chunk, left_chunks)
        return F.log_softmax(logits.float(), -1), olens
