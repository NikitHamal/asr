"""Exact Levenshtein WER / CER (strict + orthography-lenient). Pure python, no deps."""
from __future__ import annotations
from typing import Sequence

from shrota3.text import normalize_asr, lenient_key


def edit_distance(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def _rate(refs: list[str], hyps: list[str], unit: str) -> tuple[float, int, int]:
    errs = tot = 0
    for r, h in zip(refs, hyps):
        rs, hs = (r.split(), h.split()) if unit == "word" else (list(r), list(h))
        errs += edit_distance(rs, hs)
        tot += len(rs)
    return 100.0 * errs / max(1, tot), errs, tot


def score(refs: list[str], hyps: list[str]) -> dict:
    """refs/hyps are raw strings; both are normalised the same way before scoring."""
    R = [normalize_asr(r) for r in refs]
    H = [normalize_asr(h) for h in hyps]
    wer, we, wn = _rate(R, H, "word")
    cer, _, _ = _rate(R, H, "char")
    lwer, _, _ = _rate([lenient_key(r) for r in R], [lenient_key(h) for h in H], "word")
    exact = 100.0 * sum(r == h for r, h in zip(R, H)) / max(1, len(R))
    return {"wer": round(wer, 3), "cer": round(cer, 3), "wer_lenient": round(lwer, 3),
            "sent_exact": round(exact, 2), "n_utts": len(R), "n_words": wn, "word_errors": we}
