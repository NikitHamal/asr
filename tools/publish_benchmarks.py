#!/usr/bin/env python3
"""Unified benchmark publisher for NikitHamal/asr.

Reads raw evaluator JSON outputs (a unified --source bundle, or overrides from
--tiny-eval, --swara-eval, --large-eval, --tiny-streaming-eval,
--swara-streaming-eval, and --split-manifest), validates all generated
artifacts against schemas/shrota-benchmarks.v1.schema.json and
tools/manifest_v1.py, and atomically writes:
  - benchmarks.json
  - model_tiny_v8/bench.json
  - model_swara/bench.json (when swara section is present)
  - tiers.json (updating manifest_v1.models[*].metrics.{wer,wer_all,cer} and latency.rtf)

Usage:
  python3 tools/publish_benchmarks.py --source data/benchmark_source.json --repo-dir .
  python3 tools/publish_benchmarks.py --source data/benchmark_source.json --repo-dir . --check
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from manifest_v1 import validate_manifest

BENCH_SCHEMA_VERSION = "shrota-benchmarks.v1"
VALID_FAMILIES = ("tiny", "large", "both")
EXAM_TO_SPLIT = {
    "slr54": "test_slr54",
    "fleurs": "test_fleurs",
    "cv17": "test_cv17",
    "iv_text": "test_ivv",
    "iv_official": "test_ivvalid",
}
SPLIT_TO_EXAM = {sp: ex for ex, sp in EXAM_TO_SPLIT.items()}
SPLIT_TO_BENCH_LABEL = {
    "test_slr54": "OpenSLR54 test",
    "test_fleurs": "FLEURS test",
    "test_cv17": "Common Voice 17 test",
    "test_ivv": "IndicVoices valid (text-disjoint)",
    "test_ivvalid": "IndicVoices official valid (text+speaker-disjoint)",
}
DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


from decimal import Decimal, ROUND_HALF_UP


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _round1(v: float | None) -> float | None:
    if v is None:
        return None
    return float(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _round2(v: float | None) -> float | None:
    if v is None:
        return None
    return float(Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def validate_benchmarks_doc(doc: Any) -> list[str]:
    """Zero-dependency validator against schemas/shrota-benchmarks.v1.schema.json."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["root must be a JSON object"]

    allowed_root = {
        "schema_version", "updated", "metric", "methodology",
        "baseline_status", "iv_note", "split_manifest", "exams", "systems",
    }
    extra_root = set(doc.keys()) - allowed_root
    if extra_root:
        errors.append(f"root has unexpected keys: {sorted(extra_root)}")

    if doc.get("schema_version") != BENCH_SCHEMA_VERSION:
        errors.append(f"schema_version must be {BENCH_SCHEMA_VERSION!r}, got {doc.get('schema_version')!r}")

    updated = doc.get("updated")
    if not isinstance(updated, str) or not DATE_RE.match(updated):
        errors.append(f"updated must match YYYY-MM-DD, got {updated!r}")

    for k in ("metric", "methodology", "baseline_status", "iv_note"):
        if not isinstance(doc.get(k), str) or not doc[k].strip():
            errors.append(f"{k} must be a non-empty string")

    sm = doc.get("split_manifest")
    if sm is not None:
        if not isinstance(sm, dict):
            errors.append("split_manifest must be an object or null")
        else:
            splits_map = sm.get("splits")
            if splits_map is not None:
                if not isinstance(splits_map, dict):
                    errors.append("split_manifest.splits must be an object")
                else:
                    for sp_name, sp_meta in splits_map.items():
                        if not isinstance(sp_meta, dict):
                            errors.append(f"split_manifest.splits.{sp_name} must be an object")
                            continue
                        if not isinstance(sp_meta.get("clips"), int) or sp_meta["clips"] < 0:
                            errors.append(f"split_manifest.splits.{sp_name}.clips must be int >= 0")
                        if sp_meta.get("train_text_overlap") != 0:
                            errors.append(
                                f"split_manifest.splits.{sp_name}.train_text_overlap must be 0, "
                                f"got {sp_meta.get('train_text_overlap')!r}"
                            )
                        if sp_name == "test_ivvalid" and sp_meta.get("train_speaker_overlap") not in (0, None):
                            errors.append(
                                f"split_manifest.splits.test_ivvalid.train_speaker_overlap must be 0"
                            )

    exams = doc.get("exams")
    exam_ids: list[str] = []
    if not isinstance(exams, list) or not exams:
        errors.append("exams must be a non-empty array")
    else:
        seen_exams: set[str] = set()
        for i, ex in enumerate(exams):
            pfx = f"exams[{i}]"
            if not isinstance(ex, dict):
                errors.append(f"{pfx} must be an object")
                continue
            extra = set(ex.keys()) - {"id", "label", "short", "description"}
            if extra:
                errors.append(f"{pfx} has unexpected keys: {sorted(extra)}")
            for k in ("id", "label", "short", "description"):
                if not isinstance(ex.get(k), str) or not ex[k].strip():
                    errors.append(f"{pfx}.{k} must be a non-empty string")
            eid = ex.get("id")
            if isinstance(eid, str):
                if eid in seen_exams:
                    errors.append(f"{pfx}.id duplicate exam id {eid!r}")
                seen_exams.add(eid)
                exam_ids.append(eid)

    systems = doc.get("systems")
    if not isinstance(systems, list) or not systems:
        errors.append("systems must be a non-empty array")
    else:
        seen_sys: set[str] = set()
        required_metric_keys = {"slr54", "fleurs", "cv17", "iv_text", "iv_official"}
        for i, sys_e in enumerate(systems):
            pfx = f"systems[{i}]"
            if not isinstance(sys_e, dict):
                errors.append(f"{pfx} must be an object")
                continue
            allowed_sys = {
                "id", "name", "family", "mine", "size", "detail",
                "decoder", "availability", "evidence", "metrics",
                "streaming_320ms",
            }
            extra = set(sys_e.keys()) - allowed_sys
            if extra:
                errors.append(f"{pfx} has unexpected keys: {sorted(extra)}")
            for k in ("id", "name", "size", "detail", "decoder", "availability", "evidence"):
                if not isinstance(sys_e.get(k), str) or not sys_e[k].strip():
                    errors.append(f"{pfx}.{k} must be a non-empty string")
            sid = sys_e.get("id")
            if isinstance(sid, str):
                if sid in seen_sys:
                    errors.append(f"{pfx}.id duplicate system id {sid!r}")
                seen_sys.add(sid)
            if sys_e.get("family") not in VALID_FAMILIES:
                errors.append(f"{pfx}.family must be one of {VALID_FAMILIES}")
            if not isinstance(sys_e.get("mine"), bool):
                errors.append(f"{pfx}.mine must be boolean")
            met = sys_e.get("metrics")
            if not isinstance(met, dict):
                errors.append(f"{pfx}.metrics must be an object")
            else:
                missing_m = required_metric_keys - set(met.keys())
                if missing_m:
                    errors.append(f"{pfx}.metrics missing required keys: {sorted(missing_m)}")
                for mk, mv in met.items():
                    if mv is not None and (not _is_num(mv) or mv < 0 or mv > 200):
                        errors.append(f"{pfx}.metrics.{mk} must be number in [0, 200] or null")
            st = sys_e.get("streaming_320ms")
            if st is not None:
                if not isinstance(st, dict) or not st:
                    errors.append(f"{pfx}.streaming_320ms must be a non-empty object")
                else:
                    for sp_name, sp_rec in st.items():
                        if not isinstance(sp_rec, dict):
                            errors.append(f"{pfx}.streaming_320ms.{sp_name} must be an object")
                            continue
                        for rk in ("streaming_greedy_wer", "streaming_beam_lm_wer", "avgChunkMs", "maxChunkMs", "rtf"):
                            rv = sp_rec.get(rk)
                            if not _is_num(rv) or rv < 0:
                                errors.append(f"{pfx}.streaming_320ms.{sp_name}.{rk} must be a non-negative number")
                            elif rk.endswith("_wer") and rv > 200:
                                errors.append(f"{pfx}.streaming_320ms.{sp_name}.{rk} must be <= 200")
                        aed_v = sp_rec.get("streaming_beam_lm_aed_wer")
                        if aed_v is not None and (not _is_num(aed_v) or aed_v < 0 or aed_v > 200):
                            errors.append(f"{pfx}.streaming_320ms.{sp_name}.streaming_beam_lm_aed_wer must be in [0, 200] or null")

    return errors


def _pick_headline_wer(split_entry: dict | None) -> float | None:
    if not isinstance(split_entry, dict):
        return None
    aed = split_entry.get("beam_lm_aed")
    if isinstance(aed, dict) and _is_num(aed.get("wer")):
        return float(aed["wer"])
    blm = split_entry.get("beam_lm")
    if isinstance(blm, dict) and _is_num(blm.get("wer")):
        return float(blm["wer"])
    gr = split_entry.get("greedy")
    if isinstance(gr, dict) and _is_num(gr.get("wer")):
        return float(gr["wer"])
    return None


def _pick_headline_cer(split_entry: dict | None) -> float | None:
    if not isinstance(split_entry, dict):
        return None
    blm = split_entry.get("beam_lm")
    if isinstance(blm, dict) and _is_num(blm.get("cer")):
        return float(blm["cer"])
    gr = split_entry.get("greedy")
    if isinstance(gr, dict) and _is_num(gr.get("cer")):
        return float(gr["cer"])
    return None


def _merge_tiny_eval(source: dict, tiny_eval: dict) -> dict:
    merged = copy.deepcopy(source)
    splits = tiny_eval.get("splits") if isinstance(tiny_eval.get("splits"), dict) else tiny_eval
    target_splits = merged.setdefault("tiny_v8", {}).setdefault("splits", {})
    for sp, rec in splits.items():
        if not isinstance(rec, dict):
            continue
        prev = target_splits.get(sp, {})
        updated = dict(prev)
        if "n" in rec:
            updated["n"] = rec["n"]
        if "greedy" in rec:
            updated["greedy"] = rec["greedy"]
        if "beam_lm" in rec:
            updated["beam_lm"] = rec["beam_lm"]
        target_splits[sp] = updated
    return merged


def _merge_swara_eval(source: dict, swara_eval: dict) -> dict:
    merged = copy.deepcopy(source)
    splits = swara_eval.get("splits") if isinstance(swara_eval.get("splits"), dict) else swara_eval
    target_splits = merged.setdefault("swara", {}).setdefault("splits", {})
    for sp, rec in splits.items():
        if not isinstance(rec, dict):
            continue
        prev = target_splits.get(sp, {})
        updated = dict(prev)
        for k in ("n", "greedy", "beam_lm", "beam_lm_aed"):
            if k in rec:
                updated[k] = rec[k]
        target_splits[sp] = updated
    return merged


def _merge_streaming_eval(source: dict, section_key: str, streaming_eval: dict) -> dict:
    """Merge eval_streaming_320ms.mjs JSON output into source[section_key]['streaming_320ms']."""
    merged = copy.deepcopy(source)
    splits = streaming_eval.get("splits") if isinstance(streaming_eval.get("splits"), dict) else streaming_eval
    target = merged.setdefault(section_key, {}).setdefault("streaming_320ms", {})
    for sp, rec in splits.items():
        if not isinstance(rec, dict):
            continue
        exam_id = SPLIT_TO_EXAM.get(sp, sp)
        if exam_id not in EXAM_TO_SPLIT:
            continue
        entry: dict[str, Any] = {
            "streaming_greedy_wer": _round2(rec.get("streaming_greedy_wer")),
            "streaming_beam_lm_wer": _round2(rec.get("streaming_beam_lm_wer")),
            "avgChunkMs": _round2(rec.get("avgChunkMs")),
            "maxChunkMs": _round2(rec.get("maxChunkMs")),
            "rtf": _round2(rec.get("rtf")),
        }
        if rec.get("streaming_beam_lm_aed_wer") is not None:
            entry["streaming_beam_lm_aed_wer"] = _round2(rec.get("streaming_beam_lm_aed_wer"))
        target[exam_id] = entry
    return merged


def _format_streaming_320ms(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or not raw:
        return None
    out: dict[str, Any] = {}
    for key, rec in raw.items():
        if not isinstance(rec, dict):
            continue
        exam_id = SPLIT_TO_EXAM.get(key, key)
        entry: dict[str, Any] = {
            "streaming_greedy_wer": _round2(rec.get("streaming_greedy_wer")),
            "streaming_beam_lm_wer": _round2(rec.get("streaming_beam_lm_wer")),
            "avgChunkMs": _round2(rec.get("avgChunkMs")),
            "maxChunkMs": _round2(rec.get("maxChunkMs")),
            "rtf": _round2(rec.get("rtf")),
        }
        if rec.get("streaming_beam_lm_aed_wer") is not None:
            entry["streaming_beam_lm_aed_wer"] = _round2(rec.get("streaming_beam_lm_aed_wer"))
        out[exam_id] = entry
    return out or None


def _mean_streaming_rtf(streaming_map: dict[str, Any] | None) -> float | None:
    if not isinstance(streaming_map, dict):
        return None
    rtfs = [float(rec["rtf"]) for rec in streaming_map.values() if isinstance(rec, dict) and _is_num(rec.get("rtf"))]
    if not rtfs:
        return None
    return _round2(sum(rtfs) / len(rtfs))


def _merge_large_eval(source: dict, large_eval: dict) -> dict:
    merged = copy.deepcopy(source)
    target_splits = merged.setdefault("large", {}).setdefault("splits", {})
    lm_map = large_eval.get("lm") if isinstance(large_eval.get("lm"), dict) else {}
    gr_map = large_eval.get("greedy") if isinstance(large_eval.get("greedy"), dict) else {}
    all_sp = set(lm_map.keys()) | set(gr_map.keys())
    for sp in all_sp:
        if sp not in SPLIT_TO_BENCH_LABEL:
            continue
        target_splits[sp] = {
            "greedy": gr_map.get(sp),
            "beam_lm": lm_map.get(sp),
        }
    if lm_map:
        merged["large"]["decoder"] = "Beam + dev-tuned KenLM 5-gram (reproduced via eval_large.py)"
    return merged


def build_artifacts(
    source: dict[str, Any],
    existing_tiers: dict[str, Any],
    split_manifest: dict[str, Any] | None = None,
    split_manifest_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Build (benchmarks_doc, tiny_bench_doc, tiers_doc, swara_bench_doc) from one source run."""
    tiny_src = source["tiny_v8"]
    tiny_splits = tiny_src["splits"]
    large_src = source["large"]
    large_splits = large_src["splits"]
    competitors = source["competitors"]
    for comp in competitors:
        if comp.get("family") not in VALID_FAMILIES:
            raise ValueError(f"{comp.get('id')}: family must be one of {VALID_FAMILIES}, or the row is never published")

    tiny_streaming = _format_streaming_320ms(tiny_src.get("streaming_320ms"))

    # 1. Build model_tiny_v8/bench.json
    bench_tests: dict[str, dict[str, Any]] = {}
    for exam_id, sp_name in EXAM_TO_SPLIT.items():
        rec = tiny_splits.get(sp_name)
        if not rec:
            continue
        label = rec.get("label") or SPLIT_TO_BENCH_LABEL[sp_name]
        gr = rec.get("greedy") or {}
        blm = rec.get("beam_lm") or {}
        entry: dict[str, Any] = {
            "split": sp_name,
            "exam_id": exam_id,
            "n": rec.get("n"),
            "greedy_wer": _round2(gr.get("wer")),
            "greedy_cer": _round2(gr.get("cer")),
            "beam_lm_wer": _round2(blm.get("wer")),
            "beam_lm_cer": _round2(blm.get("cer")),
        }
        if rec.get("source"):
            entry["source"] = rec["source"]
        bench_tests[label] = entry

    others_block: dict[str, dict[str, float]] = {}
    for comp in competitors:
        if comp.get("family") not in ("tiny", "both") and not comp.get("bench_name"):
            continue
        bname = comp.get("bench_name") or comp["name"]
        row: dict[str, float] = {}
        cm = comp["metrics"]
        if cm.get("slr54") is not None:
            row["OpenSLR54 test"] = _round2(cm["slr54"])
        if cm.get("fleurs") is not None:
            row["FLEURS test"] = _round2(cm["fleurs"])
        if cm.get("cv17") is not None:
            row["Common Voice 17 test"] = _round2(cm["cv17"])
        if cm.get("iv_text") is not None:
            row["IndicVoices valid (2,181-clip text-disjoint)"] = _round2(cm["iv_text"])
        if cm.get("iv_official") is not None:
            row["IndicVoices official valid (text+speaker-disjoint)"] = _round2(cm["iv_official"])
        others_block[bname] = row

    tiny_bench_doc: dict[str, Any] = {
        "model": tiny_src["model"],
        "checkpoint": tiny_src["checkpoint"],
        "decoder": tiny_src["decoder"],
        "tests": bench_tests,
        "others_same_normaliser": others_block,
        "caveats": list(tiny_src.get("caveats") or []),
    }
    if tiny_streaming is not None:
        tiny_bench_doc["streaming_320ms"] = tiny_streaming

    # 1b. Build model_swara/bench.json (when swara section is present)
    swara_src = source.get("swara")
    swara_streaming = _format_streaming_320ms(swara_src.get("streaming_320ms")) if swara_src else None
    swara_bench_doc: dict[str, Any] | None = None
    if swara_src:
        swara_tests: dict[str, dict[str, Any]] = {}
        for exam_id, sp_name in EXAM_TO_SPLIT.items():
            rec = swara_src["splits"].get(sp_name)
            if not rec:
                continue
            label = rec.get("label") or SPLIT_TO_BENCH_LABEL[sp_name]
            gr = rec.get("greedy") or {}
            blm = rec.get("beam_lm") or {}
            aed = rec.get("beam_lm_aed") or {}
            swara_tests[label] = {
                "split": sp_name,
                "exam_id": exam_id,
                "n": rec.get("n"),
                "greedy_wer": _round2(gr.get("wer")),
                "beam_lm_wer": _round2(blm.get("wer")),
                "beam_lm_aed_wer": _round2(aed.get("wer")),
                "beam_lm_aed_cer": _round2(aed.get("cer")),
            }
        swara_bench_doc = {
            "model": swara_src["model"],
            "checkpoint": swara_src["checkpoint"],
            "decoder": swara_src["decoder"],
            "tests": swara_tests,
        }
        if swara_streaming is not None:
            swara_bench_doc["streaming_320ms"] = swara_streaming

    # 2. Build benchmarks.json
    tiny_metrics = {
        exam_id: _round1(_pick_headline_wer(tiny_splits.get(sp_name)))
        for exam_id, sp_name in EXAM_TO_SPLIT.items()
    }
    large_metrics = {
        exam_id: _round1(_pick_headline_wer(large_splits.get(sp_name)))
        for exam_id, sp_name in EXAM_TO_SPLIT.items()
    }

    systems: list[dict[str, Any]] = []
    if swara_src:
        swara_sys: dict[str, Any] = {
            "id": "shrota_swara",
            "name": swara_src["name"],
            "family": "tiny",
            "mine": True,
            "size": "31.1 MB int8",
            "detail": "27.65M-parameter streaming Conformer-CTC · 320 ms chunks · 14L k=31",
            "decoder": "Beam + word LM + rescoring",
            "availability": "Run in your browser",
            "evidence": swara_src["evidence"],
            "metrics": {
                exam_id: _round1(_pick_headline_wer(swara_src["splits"].get(sp_name)))
                for exam_id, sp_name in EXAM_TO_SPLIT.items()
            },
        }
        if swara_streaming is not None:
            swara_sys["streaming_320ms"] = swara_streaming
        systems.append(swara_sys)

    tiny_sys: dict[str, Any] = {
        "id": "shrota_tiny_v8",
        "name": tiny_src.get("name", "Shrota Tiny v8"),
        "family": "tiny",
        "mine": True,
        "size": "31.1 MB int8",
        "detail": "27.65M-parameter streaming Conformer-CTC · 320 ms chunks · 14L k=31",
        "decoder": "Beam + word LM",
        "availability": "Run in your browser",
        "evidence": "model_tiny_v8/bench.json",
        "metrics": tiny_metrics,
    }
    if tiny_streaming is not None:
        tiny_sys["streaming_320ms"] = tiny_streaming
    systems.append(tiny_sys)

    for comp in competitors:
        if comp["family"] in ("tiny", "both"):
            systems.append({
                "id": comp["id"],
                "name": comp["name"],
                "family": comp["family"],
                "mine": False,
                "size": comp["size"],
                "detail": comp["detail"],
                "decoder": comp["decoder"],
                "availability": comp["availability"],
                "evidence": comp["evidence"],
                "metrics": {k: _round1(comp["metrics"].get(k)) for k in EXAM_TO_SPLIT},
            })

    systems.append({
        "id": "shrota_large",
        "name": large_src["name"],
        "family": "large",
        "mine": True,
        "size": large_src["size"],
        "detail": large_src["detail"],
        "decoder": large_src["decoder"],
        "availability": "Not released · benchmarks only",
        "evidence": large_src["evidence"],
        "metrics": large_metrics,
    })

    for comp in competitors:
        if comp["family"] == "large":
            systems.append({
                "id": comp["id"],
                "name": comp["name"],
                "family": comp["family"],
                "mine": False,
                "size": comp["size"],
                "detail": comp["detail"],
                "decoder": comp["decoder"],
                "availability": comp["availability"],
                "evidence": comp["evidence"],
                "metrics": {k: _round1(comp["metrics"].get(k)) for k in EXAM_TO_SPLIT},
            })

    benchmarks_doc: dict[str, Any] = {
        "schema_version": BENCH_SCHEMA_VERSION,
        "updated": source["updated"],
        "metric": source["metric"],
        "methodology": source["methodology"],
        "baseline_status": source["baseline_status"],
        "iv_note": source["iv_note"],
        "exams": source["exams"],
        "systems": systems,
    }
    if split_manifest is not None:
        sm_splits = {}
        for sp_name, sp_meta in (split_manifest.get("splits") or {}).items():
            sm_splits[sp_name] = {
                "clips": sp_meta["clips"],
                "train_text_overlap": sp_meta["train_text_overlap"],
                "train_speaker_overlap": sp_meta.get("train_speaker_overlap", 0),
                "refs_sha256": sp_meta.get("refs_sha256"),
            }
        benchmarks_doc["split_manifest"] = {
            "schema_version": split_manifest.get("schema_version", "shrota-split-manifest.v1"),
            "sha256": split_manifest_sha256,
            "splits": sm_splits,
        }

    # 3. Update tiers.json metrics and latency blocks
    tiers_doc = copy.deepcopy(existing_tiers)
    tiny_beam_wers = [
        float(rec["beam_lm"]["wer"])
        for rec in tiny_splits.values()
        if isinstance(rec.get("beam_lm"), dict) and _is_num(rec["beam_lm"].get("wer"))
    ]
    tiny_all_wers = [
        w for w in (_pick_headline_wer(tiny_splits.get(sp)) for sp in EXAM_TO_SPLIT.values())
        if w is not None
    ]
    tiny_cers = [
        c for c in (_pick_headline_cer(tiny_splits.get(sp)) for sp in EXAM_TO_SPLIT.values())
        if c is not None
    ]

    large_all_wers = [
        w for w in (_pick_headline_wer(large_splits.get(sp)) for sp in EXAM_TO_SPLIT.values())
        if w is not None
    ]
    large_cers = [
        c for c in (_pick_headline_cer(large_splits.get(sp)) for sp in EXAM_TO_SPLIT.values())
        if c is not None
    ]

    metrics_by_model = {
        "model_tiny_v8": {
            "wer": _round2(sum(tiny_beam_wers) / len(tiny_beam_wers)) if tiny_beam_wers else _round2(sum(tiny_all_wers) / len(tiny_all_wers)),
            "wer_all": _round2(sum(tiny_all_wers) / len(tiny_all_wers)) if tiny_all_wers else None,
            "cer": _round2(sum(tiny_cers) / len(tiny_cers)) if tiny_cers else None,
        },
        "shrota_large": {
            "wer": _round2(sum(large_all_wers) / len(large_all_wers)) if large_all_wers else None,
            "wer_all": _round2(sum(large_all_wers) / len(large_all_wers)) if large_all_wers else None,
            "cer": _round2(sum(large_cers) / len(large_cers)) if large_cers else None,
        },
    }
    rtf_by_model = {
        "model_tiny_v8": _mean_streaming_rtf(tiny_streaming),
        "model_swara": _mean_streaming_rtf(swara_streaming),
    }

    for model_entry in tiers_doc.get("manifest_v1", {}).get("models", []):
        mid = model_entry.get("id")
        if mid in metrics_by_model:
            met = model_entry.setdefault("metrics", {})
            met.update(metrics_by_model[mid])
        if mid in rtf_by_model and rtf_by_model[mid] is not None:
            lat = model_entry.setdefault("latency", {})
            lat["rtf"] = rtf_by_model[mid]

    return benchmarks_doc, tiny_bench_doc, tiers_doc, swara_bench_doc


def _write_atomic_all(targets: list[tuple[Path, str]]) -> None:
    """Write all files to .tmp first, then atomically replace each."""
    tmps: list[tuple[Path, Path]] = []
    try:
        for path, content in targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
            tmp.write_text(content, encoding="utf-8")
            tmps.append((tmp, path))
        for tmp, path in tmps:
            os.replace(tmp, path)
    except Exception:
        for tmp, _ in tmps:
            if tmp.exists():
                tmp.unlink()
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Validate and publish Shrota public benchmark manifests atomically.")
    ap.add_argument("--source", type=Path, required=True, help="Path to unified benchmark source JSON.")
    ap.add_argument("--repo-dir", type=Path, default=Path("."), help="Path to asr repository root.")
    ap.add_argument("--tiny-eval", type=Path, default=None, help="Optional raw eval_tiny.py JSON output to merge.")
    ap.add_argument("--swara-eval", type=Path, default=None, help="Optional raw Swara eval JSON output to merge.")
    ap.add_argument("--large-eval", type=Path, default=None, help="Optional raw eval_large.py results.json to merge.")
    ap.add_argument(
        "--tiny-streaming-eval",
        type=Path,
        default=None,
        help="Optional eval_streaming_320ms.mjs JSON output to merge for model_tiny_v8.",
    )
    ap.add_argument(
        "--swara-streaming-eval",
        type=Path,
        default=None,
        help="Optional eval_streaming_320ms.mjs JSON output to merge for model_swara.",
    )
    ap.add_argument("--split-manifest", type=Path, default=None, help="Optional split_manifest.json from build_tests.py.")
    ap.add_argument("--check", action="store_true", help="Verify committed files match generated output without writing.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_dir = args.repo_dir.resolve()

    source = json.loads(args.source.read_text(encoding="utf-8"))
    if args.tiny_eval is not None:
        source = _merge_tiny_eval(source, json.loads(args.tiny_eval.read_text(encoding="utf-8")))
    if args.swara_eval is not None:
        source = _merge_swara_eval(source, json.loads(args.swara_eval.read_text(encoding="utf-8")))
    if args.large_eval is not None:
        source = _merge_large_eval(source, json.loads(args.large_eval.read_text(encoding="utf-8")))
    if args.tiny_streaming_eval is not None:
        source = _merge_streaming_eval(
            source, "tiny_v8", json.loads(args.tiny_streaming_eval.read_text(encoding="utf-8"))
        )
    if args.swara_streaming_eval is not None:
        source = _merge_streaming_eval(
            source, "swara", json.loads(args.swara_streaming_eval.read_text(encoding="utf-8"))
        )

    split_manifest = None
    split_manifest_sha256 = None
    if args.split_manifest is not None:
        raw_bytes = args.split_manifest.read_bytes()
        split_manifest = json.loads(raw_bytes.decode("utf-8"))
        split_manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    tiers_path = repo_dir / "tiers.json"
    existing_tiers = json.loads(tiers_path.read_text(encoding="utf-8"))

    benchmarks_doc, tiny_bench_doc, tiers_doc, swara_bench_doc = build_artifacts(
        source,
        existing_tiers,
        split_manifest=split_manifest,
        split_manifest_sha256=split_manifest_sha256,
    )

    bench_errs = validate_benchmarks_doc(benchmarks_doc)
    if bench_errs:
        print("FAIL benchmarks.json schema validation:", file=sys.stderr)
        for e in bench_errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    tiers_errs = validate_manifest(tiers_doc)
    if tiers_errs:
        print("FAIL tiers.json manifest_v1 validation:", file=sys.stderr)
        for e in tiers_errs:
            print(f"  - {e}", file=sys.stderr)
        return 1

    targets = [
        (repo_dir / "benchmarks.json", json.dumps(benchmarks_doc, indent=2, ensure_ascii=False) + "\n"),
        (repo_dir / "model_tiny_v8" / "bench.json", json.dumps(tiny_bench_doc, indent=2, ensure_ascii=False) + "\n"),
        (tiers_path, json.dumps(tiers_doc, indent=2, ensure_ascii=False) + "\n"),
    ]
    if swara_bench_doc is not None:
        targets.append(
            (repo_dir / "model_swara" / "bench.json", json.dumps(swara_bench_doc, indent=2, ensure_ascii=False) + "\n")
        )

    target_labels = ", ".join(str(p.relative_to(repo_dir)) for p, _ in targets)
    if args.check:
        mismatches = []
        for path, expected in targets:
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                mismatches.append(str(path.relative_to(repo_dir)))
        if mismatches:
            print(f"FAIL out of sync: {', '.join(mismatches)}", file=sys.stderr)
            return 1
        print(f"OK   {target_labels} are valid and in sync.")
        return 0

    _write_atomic_all(targets)
    print(f"OK   Published {target_labels} atomically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
