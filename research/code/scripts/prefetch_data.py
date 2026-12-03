#!/usr/bin/env python3
"""Resumable, parallel prefetch of every public Nepali ASR corpus used by Shrota v3.

Run on the CPU box *before* the GPU box exists so that GPU time starts at step 0 of training:
    python scripts/prefetch_data.py --root /work/shrota3/raw            # everything
    python scripts/prefetch_data.py --root /work/shrota3/raw --only fleurs cv17

Token is read from $HF_TOKEN or /tmp/hf_token (never written anywhere).
"""
from __future__ import annotations
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SOURCES = {
    # name: (repo_id, repo_type, allow patterns)
    "fleurs": ("google/fleurs", "dataset", ["data/ne_np/*"]),
    "slr54": ("spktsagar/openslr-nepali-asr-cleaned", "dataset", ["README.md", "data/*"]),
    "cv17": ("rakshya34/common_voice_nepali_17", "dataset", ["data/*", "README.md"]),
    "shunya": ("shunyalabs/nepali-speech-dataset", "dataset", ["README.md", "data/*"]),
}


def token() -> str | None:
    t = os.environ.get("HF_TOKEN")
    if t:
        return t.strip()
    p = Path("/tmp/hf_token")
    return p.read_text().strip() if p.exists() else None


def fetch_one(repo, rtype, fname, root, tok):
    from huggingface_hub import hf_hub_download
    for attempt in range(5):
        try:
            return hf_hub_download(repo, fname, repo_type=rtype, token=tok, local_dir=str(root / repo.replace("/", "__")))
        except Exception as e:  # noqa: BLE001
            time.sleep(3 * (attempt + 1))
            err = e
    raise RuntimeError(f"{repo}/{fname}: {err}")


def main():
    from fnmatch import fnmatch
    from huggingface_hub import HfApi
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/work/shrota3/raw")
    ap.add_argument("--only", nargs="*", default=list(SOURCES))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    tok = token()
    api, root = HfApi(token=tok), Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in a.only:
        repo, rtype, pats = SOURCES[name]
        files = [s.rfilename for s in api.dataset_info(repo).siblings]
        sel = [f for f in files if any(fnmatch(f, p) for p in pats)]
        print(f"[prefetch] {name}: {len(sel)} files", flush=True)
        jobs += [(repo, rtype, f) for f in sel]
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch_one, r, t, f, root, tok): (r, f) for r, t, f in jobs}
        for fu in as_completed(futs):
            done += 1
            print(f"[prefetch] {done}/{len(jobs)} {futs[fu][1]} ({time.time()-t0:.0f}s)", flush=True)
            fu.result()
    print("[prefetch] ALL_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
