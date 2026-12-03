#!/usr/bin/env python3
"""Import official IndicVoices Nepali archives into Shrota waveform shards.

The official archives contain long recordings plus JSON segment annotations.  This
script slices the annotated speech turns, removes non-speech markup, resamples to
16 kHz, and creates deterministic speaker-disjoint train/dev/test splits.

Safety properties:
  * existing Shrota dev/test text is blocked from IndicVoices train;
  * IndicVoices dev/test speakers never occur in IndicVoices train;
  * IndicVoices dev/test sentences that occur in the existing Shrota train text
    are excluded, and IndicVoices train sentences overlapping any dev/test text
    are excluded;
  * no audio from an IndicVoices dev/test speaker is used for training.

Example:
    python scripts/prepare_indicvoices.py \
        --archives /work/data/iv_official/v4_Nepali_train.tgz \
        --base-manifest /work/shrota3/cache/manifest.jsonl \
        --out /work/shrota3/cache_iv
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shrota3.text import devanagari_ratio, normalize_asr  # noqa: E402
from scripts.build_shards import decode_bytes, write_shard  # noqa: E402

TAG_RE = re.compile(r"<[^>]*>")
SPACE_RE = re.compile(r"\s+")


def clean_transcript(text: str) -> str:
    text = TAG_RE.sub(" ", text)
    return normalize_asr(SPACE_RE.sub(" ", text).strip())


def speaker_split(speaker: str) -> str:
    h = int(hashlib.sha256(speaker.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 2:
        return "test_iv"
    if h < 4:
        return "dev_iv"
    return "train"


def quality_ok(meta: dict) -> bool:
    report = meta.get("verification_report") or {}
    bad = (
        "wrong_language", "skipping_words", "unclear_audio", "bad_extempore_quality",
        "incorrect_text_prompt", "echo_present", "chatter_persistent",
    )
    return not any(bool(report.get(k)) for k in bad)


class ShardWriter:
    def __init__(self, out: Path, prefix: str, max_samples: int = 268_000_000):
        self.out, self.prefix, self.max_samples = out, prefix, max_samples
        self.waves: list[np.ndarray] = []
        self.metas: list[dict] = []
        self.n = 0
        self.index = 0
        self.rows: list[dict] = []

    def add(self, wave: np.ndarray, meta: dict) -> None:
        self.waves.append(wave)
        self.metas.append(meta)
        self.n += len(wave)
        if self.n >= self.max_samples:
            self.flush()

    def flush(self) -> None:
        if not self.waves:
            return
        name = f"{self.prefix}_{self.index:03d}.npy"
        self.rows.extend(write_shard(self.out, name, self.waves, self.metas))
        print(f"[shard] {name}: {len(self.waves)} clips, {self.n / 16000 / 3600:.2f} h", flush=True)
        self.waves, self.metas, self.n = [], [], 0
        self.index += 1


def process_archive(path: Path, out: Path) -> list[dict]:
    version = path.name.split("_")[0]
    manifest_path = out / f"iv_{version}_manifest.jsonl"
    if manifest_path.exists():
        print(f"[skip] {manifest_path} exists", flush=True)
        return [json.loads(x) for x in manifest_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    writer = ShardWriter(out, f"iv_{version}")
    pending: dict[str, tuple[dict, str]] = {}
    stats = Counter()
    with tarfile.open(path, mode="r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            p = Path(member.name)
            stem = p.stem
            if p.suffix == ".json":
                meta = json.load(tf.extractfile(member))
                pending[stem] = (meta, member.name)
                continue
            if p.suffix.lower() not in (".wav", ".flac") or stem not in pending:
                continue
            meta, json_name = pending.pop(stem)
            stats["recordings"] += 1
            if not quality_ok(meta):
                stats["rejected_recordings"] += 1
                continue
            try:
                wave = decode_bytes(tf.extractfile(member).read())
            except Exception:
                stats["decode_failures"] += 1
                continue
            spk = str(meta.get("speaker_id") or f"unknown_{stem}")
            split = speaker_split(spk)
            scenario = str(meta.get("scenario") or "unknown")
            for i, seg in enumerate(meta.get("verbatim") or []):
                stats["segments"] += 1
                try:
                    start, end = float(seg["start"]), float(seg["end"])
                except Exception:
                    stats["bad_segment"] += 1
                    continue
                dur = end - start
                text = clean_transcript(str(seg.get("text") or ""))
                cps = len(text.replace(" ", "")) / max(dur, 1e-3)
                if not (0.5 <= dur <= 20.0) or not text:
                    stats["bad_duration_or_empty"] += 1
                    continue
                if devanagari_ratio(text) < 0.6 or not 1.5 <= cps <= 40.0:
                    stats["rejected_text"] += 1
                    continue
                a, b = max(0, int(start * 16000)), min(len(wave), int(end * 16000))
                if b <= a:
                    stats["bad_slice"] += 1
                    continue
                row = {
                    "id": f"iv_{version}_{stem}_{i:04d}",
                    "spk": f"iv_{spk}",
                    "dom": "indicvoices",
                    "scenario": scenario,
                    "text": text,
                    "split": split,
                }
                writer.add(wave[a:b].copy(), row)
                stats[f"accepted_{split}"] += 1
            if stats["recordings"] % 100 == 0:
                print(f"[{version}] recordings={stats['recordings']} segments={stats['segments']}", flush=True)
    writer.flush()
    manifest_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in writer.rows), encoding="utf-8")
    print(f"[{version}] done {dict(stats)}", flush=True)
    return writer.rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", nargs="+", required=True)
    ap.add_argument("--base-manifest", default="/work/shrota3/cache/manifest.jsonl")
    ap.add_argument("--out", default="/work/shrota3/cache_iv")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for archive in args.archives:
        rows.extend(process_archive(Path(archive), out))

    base = [json.loads(x) for x in Path(args.base_manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
    base_train_text = {r["text"] for r in base if r["split"] == "train"}
    base_eval_text = {r["text"] for r in base if r["split"].startswith("dev") or r["split"].startswith("test")}

    # An IndicVoices test/dev sentence is admissible only if the existing Shrota
    # train set does not already contain it.  This keeps the new test genuinely
    # unseen even for the combined corpus.
    iv_eval_text = {r["text"] for r in rows if r["split"] in ("dev_iv", "test_iv")}
    admissible_eval = iv_eval_text - base_train_text
    for r in rows:
        if r["split"] in ("dev_iv", "test_iv") and r["text"] not in admissible_eval:
            r["split"] = "excluded_text_overlap"
    blocked = base_eval_text | {r["text"] for r in rows if r["split"] in ("dev_iv", "test_iv")}
    for r in rows:
        if r["split"] == "train" and r["text"] in blocked:
            r["split"] = "excluded_text_overlap"

    manifest = out / "manifest_iv.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tab = {}
    for r in rows:
        t = tab.setdefault(r["split"], {"clips": 0, "hours": 0.0, "speakers": set(), "texts": set()})
        t["clips"] += 1
        t["hours"] += r["dur"] / 3600
        t["speakers"].add(r["spk"])
        t["texts"].add(r["text"])
    tr_spk = {r["spk"] for r in rows if r["split"] == "train"}
    tr_text = {r["text"] for r in rows if r["split"] == "train"}
    audit = {
        "splits": {k: {"clips": v["clips"], "hours": round(v["hours"], 2), "speakers": len(v["speakers"]),
                        "unique_texts": len(v["texts"])} for k, v in sorted(tab.items())},
        "leak_checks": {
            "speaker_overlap_iv_train_vs_iv_dev_test": len(tr_spk & {r["spk"] for r in rows if r["split"] in ("dev_iv", "test_iv")}),
            "text_overlap_iv_train_vs_iv_dev_test": len(tr_text & {r["text"] for r in rows if r["split"] in ("dev_iv", "test_iv")}),
            "text_overlap_iv_train_vs_existing_dev_test": len(tr_text & base_eval_text),
            "text_overlap_existing_train_vs_iv_dev_test": len(base_train_text & {r["text"] for r in rows if r["split"] in ("dev_iv", "test_iv")}),
        },
    }
    (out / "iv_audit.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()