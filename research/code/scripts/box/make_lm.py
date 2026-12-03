#!/usr/bin/env python3
"""make_lm.py --cache DIR --out lm.json.gz : pruned word 3-gram (browser format) from TRAIN transcripts only;
any sentence that also occurs in a non-train split (dev/test/excluded) is removed -> the LM can never know an eval sentence."""
import argparse, gzip, json, sys
from pathlib import Path
sys.path.insert(0, "/work/Shrota"); sys.path.insert(0, "/work/Shrota/scripts")
from shrota3.data import read_manifest
from shrota3.decode import NgramLM
from web_release import prune_lm
ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
rows = read_manifest(Path(a.cache) / "manifest.jsonl")
held = {r["text"] for r in rows if r["split"] != "train" and not r["split"].startswith("excluded_quality")}
train = list({r["text"] for r in rows if r["split"] == "train"})
sents = [s.split() for s in train if s not in held]
lm = NgramLM(3).fit(sents)
d = prune_lm(lm, 3, 2, 2, 2, 2)
with gzip.open(a.out, "wb", compresslevel=9) as f:
    f.write(json.dumps(d, separators=(",", ":"), ensure_ascii=False).encode())
print(f"[lm] sentences={len(sents):,} vocab={lm.V:,} held-out removed={len(held):,} -> {a.out}")
