#!/usr/bin/env python3
"""Build the word-level n-gram LM used for CTC beam-search shallow fusion.

Text = train transcripts (leak-free manifest, split=='train' only) + optional Nepali news/web text parquet shards.
All eval/dev texts are removed from the LM text (sentence-exact), so the LM can never "know" a test sentence.

    python scripts/build_lm.py --cache /work/shrota3/cache --out /work/shrota3/cache/lm3.gz \
        --text-parquet '/work/shrota3/text/*.parquet' --text-col Article --max-sent 3000000
"""
from __future__ import annotations
import argparse
import glob
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shrota3.data import read_manifest
from shrota3.decode import NgramLM
from shrota3.text import normalize_asr, devanagari_ratio


def sentences_from_parquet(pattern, col, limit):
    import pyarrow.parquet as pq
    n = 0
    for p in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(p)
        for g in range(pf.num_row_groups):
            for t in pf.read_row_group(g, columns=[col]).column(col).to_pylist():
                for s in re.split(r"[\u0964?!\n]+", t or ""):
                    s = normalize_asr(s)
                    if 3 <= len(s.split()) <= 40 and devanagari_ratio(s) > 0.9:
                        yield s
                        n += 1
                        if n >= limit:
                            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/work/shrota3/cache")
    ap.add_argument("--out", default="/work/shrota3/cache/lm3.gz")
    ap.add_argument("--text-parquet", default=None)
    ap.add_argument("--text-col", default="Article")
    ap.add_argument("--max-sent", type=int, default=3_000_000)
    ap.add_argument("--order", type=int, default=3)
    a = ap.parse_args()
    rows = read_manifest(Path(a.cache) / "manifest.jsonl")
    held = {r["text"] for r in rows if r["split"] != "train" and not r["split"].startswith("excluded_quality")}
    train = list({r["text"] for r in rows if r["split"] == "train"})
    sents = [s.split() for s in train if s not in held]
    extra = 0
    if a.text_parquet:
        for s in sentences_from_parquet(a.text_parquet, a.text_col, a.max_sent):
            if s not in held:
                sents.append(s.split())
                extra += 1
    lm = NgramLM(a.order).fit(sents)
    lm.save(a.out)
    print(f"[lm] order={a.order} sentences={len(sents):,} (extra text {extra:,}) vocab={lm.V:,} held-out sentences removed={len(held):,} -> {a.out}")


if __name__ == "__main__":
    main()
