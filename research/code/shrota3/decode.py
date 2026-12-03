"""Greedy CTC + CTC prefix beam search with word-level n-gram LM shallow fusion.

The LM is a small interpolated absolute-discount word n-gram (pure python; trains on millions of
sentences in RAM).  Fusion happens only when a word is completed (piece starting with '▁').
"""
from __future__ import annotations
import gzip
import math
import pickle
from collections import defaultdict, Counter
from typing import Iterable

import numpy as np

from shrota3.tokenizer import BLANK

NEG = -1e30


def lse(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


def greedy(logp: np.ndarray, tok) -> str:
    return tok.decode(tok.collapse(logp.argmax(-1).tolist()))


class NgramLM:
    """Interpolated absolute-discounting word n-gram. logprob() returns natural-log probability."""

    def __init__(self, order: int = 3, discount: float = 0.75):
        self.order, self.D = order, discount
        self.c = [defaultdict(Counter) for _ in range(order)]  # c[k][ctx(len k)][w]
        self.tot: list[dict] = [dict() for _ in range(order)]
        self.V = 0
        self.N = 0

    def fit(self, sentences: Iterable[list[str]]) -> "NgramLM":
        for s in sentences:
            w = ["<s>"] * (self.order - 1) + list(s) + ["</s>"]
            for i in range(self.order - 1, len(w)):
                for k in range(self.order):
                    self.c[k][tuple(w[i - k:i])][w[i]] += 1
        for k in range(self.order):
            self.tot[k] = {ctx: sum(cn.values()) for ctx, cn in self.c[k].items()}
        self.V = len(self.c[0][()])
        self.N = self.tot[0][()]
        return self

    def logprob(self, hist: tuple, w: str) -> float:
        hist = tuple(["<s>"] * (self.order - 1) + list(hist))[-(self.order - 1):] if self.order > 1 else ()
        p = (self.c[0][()].get(w, 0) + 0.01) / (self.N + 0.01 * (self.V + 1))  # unigram, smoothed
        for k in range(1, self.order):
            ctx = hist[len(hist) - k:]
            tot = self.tot[k].get(ctx)
            if not tot:
                continue
            cn = self.c[k][ctx]
            p = max(cn.get(w, 0) - self.D, 0) / tot + (self.D * len(cn) / tot) * p
        return math.log(p)

    def sentence_logprob(self, words: list[str]) -> float:
        h, s = [], 0.0
        for w in words + ["</s>"]:
            s += self.logprob(tuple(h), w)
            h.append(w)
        return s

    def save(self, path: str) -> None:
        with gzip.open(path, "wb") as f:
            pickle.dump({"order": self.order, "D": self.D, "c": [dict(x) for x in self.c], "tot": self.tot,
                         "V": self.V, "N": self.N}, f, protocol=4)

    @classmethod
    def load(cls, path: str) -> "NgramLM":
        with gzip.open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(d["order"], d["D"])
        for k, x in enumerate(d["c"]):
            m.c[k] = defaultdict(Counter, x)
        m.tot, m.V, m.N = d["tot"], d["V"], d["N"]
        return m


def beam_search(logp: np.ndarray, tok, lm: NgramLM | None = None, alpha: float = 0.5, beta: float = 1.0,
                beam: int = 16, topk: int = 12, prune: float = -12.0) -> str:
    """CTC prefix beam search. logp: (T, V) natural-log posteriors."""
    # prefix -> [p_blank, p_nonblank, lm_score, words, cur_word]
    beams = {(): [0.0, NEG, 0.0, (), ""]}
    for t in range(logp.shape[0]):
        row = logp[t]
        cand = np.argpartition(-row, min(topk, len(row) - 1))[:topk]
        cand = [int(c) for c in cand if row[c] > prune] or [int(row.argmax())]
        nxt: dict = {}

        def get(prefix, ref):
            if prefix not in nxt:
                nxt[prefix] = [NEG, NEG, ref[2], ref[3], ref[4]]
            return nxt[prefix]

        for prefix, (pb, pnb, lms, words, cur) in beams.items():
            ptot = lse(pb, pnb)
            for c in cand:
                lp = float(row[c])
                if c == BLANK:
                    e = get(prefix, beams[prefix])
                    e[0] = lse(e[0], ptot + lp)
                    continue
                last = prefix[-1] if prefix else -1
                npre = prefix + (c,)
                if npre not in nxt:
                    piece = tok.piece(c)
                    nl, nw, ncur = lms, words, cur
                    if piece.startswith("\u2581"):
                        if cur:
                            if lm is not None:
                                nl += alpha * lm.logprob(words[-(lm.order - 1):], cur) + beta
                            nw = words + (cur,)
                        ncur = piece[1:]
                    else:
                        ncur = cur + piece
                    nxt[npre] = [NEG, NEG, nl, nw, ncur]
                e = nxt[npre]
                if c == last:
                    e[1] = lse(e[1], pb + lp)  # repeat only extends after a blank
                    s = get(prefix, beams[prefix])
                    s[1] = lse(s[1], pnb + lp)
                else:
                    e[1] = lse(e[1], ptot + lp)
        beams = dict(sorted(nxt.items(), key=lambda kv: -(lse(kv[1][0], kv[1][1]) + kv[1][2]))[:beam])
    best, best_s = "", NEG
    for prefix, (pb, pnb, lms, words, cur) in beams.items():
        s, ws = lse(pb, pnb) + lms, words
        if cur:
            if lm is not None:
                s += alpha * lm.logprob(ws[-(lm.order - 1):], cur) + beta
            ws = ws + (cur,)
        if lm is not None:
            s += alpha * lm.logprob(ws[-(lm.order - 1):], "</s>")
        if s > best_s:
            best_s, best = s, " ".join(ws)
    return best
