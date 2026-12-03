#!/usr/bin/env python3
"""Build the leak-free v3 corpus cache: int16 waveform shards + manifest.jsonl + data_audit.json.

    python scripts/build_shards.py --raw /work/shrota3/raw --out /work/shrota3/cache

Sources (all public, prefetched by scripts/prefetch_data.py):
    SLR54 cleaned  (~157.9k clips)   -> train / dev_slr54 / test_slr54   (speaker-disjoint AND sentence-disjoint)
    FLEURS ne_np   (official splits) -> train / dev_fleurs / test_fleurs (test is NEVER trained on)
    Common Voice 17 ne (tiny)        -> test_cv17
The private "mined" conversational / Vedic data is deliberately NOT used: its references are
agreement-filtered pseudo-labels (and may be TTS-derived), so it can neither be trusted as gold nor as
clean training text until a verified teacher re-transcribes it (plan/ARCHITECTURE_V3.md, stage C).

Quality filters on *train* only: Devanagari ratio >= 0.8, 2..35 chars/sec (drops misaligned pairs),
>= 1 word.  Every exclusion is counted in data_audit.json.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

from shrota3.text import normalize_asr, devanagari_ratio

SR = 16000


def to_int16(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        import librosa
        x = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=SR)
    return np.clip(x * 32767.0, -32768, 32767).astype(np.int16)


def decode_bytes(b: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    return to_int16(x, sr)


def write_shard(out: Path, name: str, waves: list[np.ndarray], metas: list[dict]) -> list[dict]:
    off = 0
    for w, m in zip(waves, metas):
        m.update(shard=name, off=off, n=len(w), dur=round(len(w) / SR, 3))
        off += len(w)
    np.save(out / name, np.concatenate(waves) if waves else np.zeros(0, np.int16))
    return metas


def slr54_zip(args):
    zpath, tsv, out, name = args
    out = Path(out)
    meta_by_id = tsv
    waves, metas, bad = [], [], 0
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if not n.endswith(".flac"):
                continue
            uid = Path(n).stem
            if uid not in meta_by_id:
                bad += 1
                continue
            try:
                w = decode_bytes(z.read(n))
            except Exception:  # noqa: BLE001
                bad += 1
                continue
            spk, text = meta_by_id[uid]
            waves.append(w)
            metas.append({"id": f"slr54_{uid}", "spk": f"slr54_{spk}", "dom": "slr54", "raw": text})
    return write_shard(out, name, waves, metas), bad


def load_slr54_tsv(path: Path) -> dict:
    d = {}
    with open(path, encoding="utf-8") as f:
        next(f)
        for l in f:
            p = l.rstrip("\r\n").split("\t")
            if len(p) >= 3:
                d[p[0]] = (p[1], p[2])
    return d


def fleurs(raw: Path, out: Path):
    base = raw / "google__fleurs" / "data" / "ne_np"
    res = {}
    for split in ("train", "dev", "test"):
        rows = {}
        for l in open(base / f"{split}.tsv", encoding="utf-8"):
            p = l.rstrip("\n").split("\t")
            if len(p) >= 4:
                rows[p[1]] = p
        waves, metas = [], []
        with tarfile.open(base / "audio" / f"{split}.tar.gz") as tf:
            for m in tf:
                fn = Path(m.name).name
                if not m.isfile() or fn not in rows:
                    continue
                try:
                    w = decode_bytes(tf.extractfile(m).read())
                except Exception:  # noqa: BLE001
                    continue
                p = rows[fn]
                waves.append(w)
                metas.append({"id": f"fleurs_{split}_{fn[:-4]}", "spk": f"fleurs_{split}_{p[0]}", "dom": "fleurs", "raw": p[2]})
        res[split] = write_shard(out, f"fleurs_{split}.npy", waves, metas)
        print(f"[fleurs] {split}: {len(metas)} clips", flush=True)
    return res


def cv17(raw: Path, out: Path):
    import pyarrow.parquet as pq
    waves, metas = [], []
    for p in sorted((raw / "rakshya34__common_voice_nepali_17" / "data").glob("*.parquet")):
        for i, r in enumerate(pq.read_table(p).to_pylist()):
            try:
                waves.append(decode_bytes(r["audio"]["bytes"]))
                metas.append({"id": f"cv17_{i}", "spk": f"cv17_{i}", "dom": "cv17", "raw": r["transcription"]})
            except Exception:  # noqa: BLE001
                continue
    print(f"[cv17] {len(metas)} clips decoded", flush=True)
    return write_shard(out, "cv17.npy", waves, metas) if metas else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/work/shrota3/raw")
    ap.add_argument("--out", default="/work/shrota3/cache")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-zips", type=int, default=0, help="debug: only first N slr54 zips")
    ap.add_argument("--n-test-utts", type=int, default=2000)
    ap.add_argument("--n-dev-utts", type=int, default=1000)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    audit: dict = {"excluded": Counter()}

    sdir = raw / "spktsagar__openslr-nepali-asr-cleaned" / "data"
    tsv = load_slr54_tsv(sdir / "utt_spk_text_clean.tsv")
    zips = sorted(sdir.glob("asr_nepali_*.zip"))
    if a.max_zips:
        zips = zips[: a.max_zips]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(slr54_zip, [(str(z), tsv, str(out), f"slr54_{z.stem[-1]}.npy") for z in zips]))
    slr = [m for metas, _ in results for m in metas]
    audit["slr54_decode_failures"] = sum(b for _, b in results)
    print(f"[slr54] {len(slr)} clips from {len(zips)} zips", flush=True)

    fl = fleurs(raw, out)
    cv = cv17(raw, out)
    for m in slr + [x for v in fl.values() for x in v] + cv:
        m["text"] = normalize_asr(m.pop("raw"))

    # ---- splits -------------------------------------------------------------------------------
    fl_test_txt = {m["text"] for m in fl["test"]}
    fl_dev_txt = {m["text"] for m in fl["dev"]}
    cv_txt = {m["text"] for m in cv}
    audit["fleurs_text_overlap"] = {"train&test": len({m["text"] for m in fl["train"]} & fl_test_txt),
                                    "train&dev": len({m["text"] for m in fl["train"]} & fl_dev_txt),
                                    "dev&test": len(fl_dev_txt & fl_test_txt)}
    blocked = fl_test_txt | fl_dev_txt | cv_txt

    by_spk = defaultdict(list)
    for m in slr:
        by_spk[m["spk"]].append(m)
    spks = sorted(by_spk, key=lambda s: hashlib.md5(s.encode()).hexdigest())
    test_spk, dev_spk, n = set(), set(), 0
    for s in spks:  # greedy until enough utterances; speakers disjoint by construction
        if n < a.n_test_utts * 3:
            test_spk.add(s); n += len(by_spk[s])
        elif n < (a.n_test_utts + a.n_dev_utts) * 3:
            dev_spk.add(s); n += len(by_spk[s])
        else:
            break
    seen_test, seen_dev = set(), set()
    cand_test, cand_dev = [], []
    for m in slr:
        if m["spk"] in test_spk:
            cand_test.append(m)
        elif m["spk"] in dev_spk:
            cand_dev.append(m)
    # one clip per sentence in eval sets -> unique-sentence, speaker-disjoint, shuffled by hash
    h = lambda m: hashlib.md5(m["id"].encode()).hexdigest()
    for m in sorted(cand_test, key=h):
        if m["text"] and m["text"] not in seen_test and m["text"] not in blocked and len(seen_test) < a.n_test_utts:
            seen_test.add(m["text"]); m["split"] = "test_slr54"
    for m in sorted(cand_dev, key=h):
        if m["text"] and m["text"] not in seen_dev and m["text"] not in blocked and m["text"] not in seen_test and len(seen_dev) < a.n_dev_utts:
            seen_dev.add(m["text"]); m["split"] = "dev_slr54"
    eval_texts = seen_test | seen_dev | blocked
    for m in slr:
        if "split" in m:
            continue
        if m["spk"] in test_spk or m["spk"] in dev_spk:
            m["split"] = "excluded_eval_speaker"          # speaker-disjointness
        elif m["text"] in eval_texts:
            m["split"] = "excluded_text_overlap"          # sentence-disjointness
        else:
            m["split"] = "train"
    for m in fl["train"]:
        m["split"] = "excluded_text_overlap" if m["text"] in (fl_test_txt | fl_dev_txt | seen_test | cv_txt) else "train"
    for m in fl["dev"]:
        m["split"] = "dev_fleurs"
    for m in fl["test"]:
        m["split"] = "test_fleurs"
    for m in cv:
        m["split"] = "test_cv17"

    allm = slr + [x for v in fl.values() for x in v] + cv
    for m in allm:  # train-only quality filters
        if m["split"] != "train":
            continue
        cps = len(m["text"].replace(" ", "")) / max(m["dur"], 1e-3)
        if not m["text"]:
            m["split"] = "excluded_quality_empty"
        elif devanagari_ratio(m["text"]) < 0.8:
            m["split"] = "excluded_quality_script"
        elif not 2.0 <= cps <= 35.0:
            m["split"] = "excluded_quality_rate"

    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in allm:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    tab = defaultdict(lambda: {"clips": 0, "hours": 0.0, "speakers": set(), "texts": set()})
    for m in allm:
        t = tab[m["split"]]
        t["clips"] += 1; t["hours"] += m["dur"] / 3600; t["speakers"].add(m["spk"]); t["texts"].add(m["text"])
    audit["splits"] = {k: {"clips": v["clips"], "hours": round(v["hours"], 2), "speakers": len(v["speakers"]), "unique_texts": len(v["texts"])} for k, v in sorted(tab.items())}
    tr_sp = {m["spk"] for m in allm if m["split"] == "train"}
    tr_tx = {m["text"] for m in allm if m["split"] == "train"}
    audit["leak_checks"] = {
        "speaker_overlap_train_vs_dev_test_slr54": len(tr_sp & {m["spk"] for m in allm if m["split"] in ("dev_slr54", "test_slr54")}),
        "text_overlap_train_vs_test_fleurs": len(tr_tx & fl_test_txt),
        "text_overlap_train_vs_test_slr54": len(tr_tx & seen_test),
        "text_overlap_train_vs_dev_slr54": len(tr_tx & seen_dev),
        "text_overlap_train_vs_test_cv17": len(tr_tx & cv_txt),
    }
    audit["slr54_unique_text_ratio"] = round(len({m["text"] for m in slr}) / max(1, len(slr)), 4)
    audit["excluded"] = {k: v["clips"] for k, v in audit["splits"].items() if k.startswith("excluded")}
    json.dump(audit, open(out / "data_audit.json", "w"), indent=1, ensure_ascii=False, default=list)
    print(json.dumps(audit, indent=1, ensure_ascii=False, default=list), flush=True)
    print("[build_shards] ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
