#!/usr/bin/env python3
"""Merge the original Shrota cache and imported IndicVoices shards.

Creates a manifest-only view: original waveform/tokenizer/CMVN files are
symlinked, IndicVoices shards are already in --iv, and no audio is copied.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    os.symlink(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/work/shrota3/cache")
    ap.add_argument("--iv", default="/work/shrota3/cache_iv")
    ap.add_argument("--out", default="/work/shrota3/cache_iv")
    a = ap.parse_args()
    base, iv, out = Path(a.base), Path(a.iv), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.npy", "*.model", "*.vocab", "cmvn.json"):
        for src in base.glob(pattern):
            link(src, out / src.name)
    for src in iv.glob("*.npy"):
        link(src, out / src.name)
    base_rows = [json.loads(x) for x in (base / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    iv_rows = [json.loads(x) for x in (iv / "manifest_iv.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = base_rows + iv_rows
    (out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    audit = {"base": json.loads((base / "data_audit.json").read_text()),
             "indicvoices": json.loads((iv / "iv_audit.json").read_text())}
    (out / "combined_audit.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"merged {len(base_rows):,} base + {len(iv_rows):,} IndicVoices rows -> {out / 'manifest.jsonl'}")
    print(json.dumps(audit["indicvoices"]["leak_checks"], indent=1))


if __name__ == "__main__":
    main()