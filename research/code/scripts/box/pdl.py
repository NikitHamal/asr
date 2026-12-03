#!/usr/bin/env python3
"""Resumable parallel HTTP-range downloader (stdlib only).

    python3 pdl.py URL [SIZE|0] DEST [WORKERS]

* SIZE may be 0 -> taken from a HEAD / Range probe.
* Each worker writes DEST.p<k>; re-running resumes every part from its current size.
* DEST appears (atomically) only when complete, so "size(DEST) >= SIZE" is a safe completion test
  (scripts/box/iv3_prep.sh relies on that).  Parts are deleted while being concatenated.
"""
import os, sys, threading, time, urllib.request


def probe(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range", "")
        return int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length", 0))


def worker(url, part, lo, hi, state, k):
    want = hi - lo + 1
    for attempt in range(10_000):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have >= want:
            state[k] = want
            return
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={lo + have}-{hi}"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    state[k] = os.path.getsize(part)
        except Exception as e:
            print(f"[pdl] part {k} retry ({str(e)[:80]})", flush=True)
            time.sleep(min(60, 2 + attempt))


def main():
    url, size, dest = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    if os.path.exists(dest) and (size == 0 or os.path.getsize(dest) >= size):
        print("[pdl] already complete", dest)
        return
    size = size or probe(url)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    step = -(-size // n)
    rng = [(i * step, min(size, (i + 1) * step) - 1) for i in range(n) if i * step < size]
    parts = [f"{dest}.p{i}" for i in range(len(rng))]
    state = [0] * len(rng)
    ts = [threading.Thread(target=worker, args=(url, parts[i], lo, hi, state, i), daemon=True) for i, (lo, hi) in enumerate(rng)]
    [t.start() for t in ts]
    t0 = time.time()
    while any(t.is_alive() for t in ts):
        time.sleep(30)
        print(f"[pdl] {sum(state)/1e9:.2f}/{size/1e9:.2f} GB  {sum(state)/1e6/(time.time()-t0+1):.1f} MB/s(avg this run)", flush=True)
    tmp = dest + ".assembling"
    with open(tmp, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while True:
                    b = f.read(1 << 24)
                    if not b:
                        break
                    out.write(b)
            os.remove(p)
    assert os.path.getsize(tmp) == size, (os.path.getsize(tmp), size)
    os.replace(tmp, dest)
    print("[pdl] done", dest, size)


if __name__ == "__main__":
    main()
