"""Tests for asr/tools/publish_benchmarks.py and shrota-benchmarks.v1 schema validation."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import manifest_v1
import publish_benchmarks


class TestPublishBenchmarks(unittest.TestCase):
    def test_validate_committed_artifacts_in_sync(self):
        rc = publish_benchmarks.main([
            "--source", str(ROOT / "data" / "benchmark_source.json"),
            "--repo-dir", str(ROOT),
            "--check",
        ])
        self.assertEqual(rc, 0)

    def test_manifest_v1_validates_tiers_json(self):
        proc = subprocess.run(
            [sys.executable, str(TOOLS / "manifest_v1.py"), "validate", str(ROOT / "tiers.json")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        tiers = json.loads((ROOT / "tiers.json").read_text(encoding="utf-8"))
        models = {m["id"]: m for m in tiers["manifest_v1"]["models"]}
        self.assertIsNotNone(models["model_tiny_v8"]["metrics"]["wer"])
        self.assertIsNotNone(models["model_tiny_v8"]["metrics"]["wer_all"])
        self.assertIsNotNone(models["model_tiny_v8"]["metrics"]["cer"])
        self.assertIsNotNone(models["shrota_large"]["metrics"]["wer"])

    def test_schema_rejects_leaky_split_manifest_and_bad_metrics(self):
        doc = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))
        self.assertEqual(publish_benchmarks.validate_benchmarks_doc(doc), [])

        bad = json.loads(json.dumps(doc))
        bad["split_manifest"] = {
            "schema_version": "shrota-split-manifest.v1",
            "sha256": "abc",
            "splits": {"test_ivv": {"clips": 2181, "train_text_overlap": 3}},
        }
        errs = publish_benchmarks.validate_benchmarks_doc(bad)
        self.assertTrue(any("train_text_overlap" in e for e in errs), errs)

        bad2 = json.loads(json.dumps(doc))
        bad2["systems"][0]["metrics"]["slr54"] = -1.0
        errs2 = publish_benchmarks.validate_benchmarks_doc(bad2)
        self.assertTrue(any("slr54" in e for e in errs2), errs2)

    def test_atomic_publish_with_raw_tiny_eval_and_split_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "asr"
            (repo / "model_tiny_v8").mkdir(parents=True)
            shutil.copy(ROOT / "tiers.json", repo / "tiers.json")

            tiny_eval = Path(td) / "eval_tiny.json"
            tiny_eval.write_text(json.dumps({
                "splits": {
                    "test_slr54": {"n": 2000, "greedy": {"wer": 27.78, "cer": 9.1}, "beam_lm": {"wer": 24.5, "cer": 8.2}},
                    "test_ivv": {"n": 2181, "greedy": {"wer": 40.1, "cer": 15.2}, "beam_lm": {"wer": 37.4, "cer": 14.5}},
                }
            }), encoding="utf-8")

            split_manifest = Path(td) / "split_manifest.json"
            split_manifest.write_text(json.dumps({
                "schema_version": "shrota-split-manifest.v1",
                "splits": {
                    "test_slr54": {"clips": 2000, "train_text_overlap": 0, "train_speaker_overlap": 0, "refs_sha256": "a" * 64},
                    "test_ivv": {"clips": 2181, "train_text_overlap": 0, "train_speaker_overlap": 12, "refs_sha256": "b" * 64},
                    "test_ivvalid": {"clips": 1500, "train_text_overlap": 0, "train_speaker_overlap": 0, "refs_sha256": "c" * 64},
                }
            }), encoding="utf-8")

            rc = publish_benchmarks.main([
                "--source", str(ROOT / "data" / "benchmark_source.json"),
                "--repo-dir", str(repo),
                "--tiny-eval", str(tiny_eval),
                "--split-manifest", str(split_manifest),
            ])
            self.assertEqual(rc, 0)

            b = json.loads((repo / "benchmarks.json").read_text(encoding="utf-8"))
            tb = json.loads((repo / "model_tiny_v8" / "bench.json").read_text(encoding="utf-8"))
            t = json.loads((repo / "tiers.json").read_text(encoding="utf-8"))

            self.assertEqual(publish_benchmarks.validate_benchmarks_doc(b), [])
            self.assertEqual(manifest_v1.validate_manifest(t), [])

            tiny_sys = next(s for s in b["systems"] if s["id"] == "shrota_tiny_v8")
            self.assertEqual(tiny_sys["metrics"]["slr54"], 24.5)
            self.assertEqual(tiny_sys["metrics"]["iv_text"], 37.4)
            self.assertEqual(tb["tests"]["OpenSLR54 test"]["beam_lm_wer"], 24.5)
            self.assertEqual(b["split_manifest"]["splits"]["test_ivv"]["clips"], 2181)

    def test_every_source_row_is_published_and_unknown_family_fails(self):
        source = json.loads((ROOT / "data" / "benchmark_source.json").read_text(encoding="utf-8"))
        tiers = json.loads((ROOT / "tiers.json").read_text(encoding="utf-8"))
        published = {s["id"] for s in publish_benchmarks.build_artifacts(source, tiers)[0]["systems"]}
        self.assertEqual({c["id"] for c in source["competitors"]} - published, set())
        self.assertIn("ratna_asr", published)

        source["competitors"][0]["family"] = "compact"
        with self.assertRaises(ValueError):
            publish_benchmarks.build_artifacts(source, tiers)

    def test_benchmarks_and_tiny_bench_have_consistent_metrics(self):
        b = json.loads((ROOT / "benchmarks.json").read_text(encoding="utf-8"))
        tb = json.loads((ROOT / "model_tiny_v8" / "bench.json").read_text(encoding="utf-8"))

        systems = {s["id"]: s for s in b["systems"]}
        self.assertIsNotNone(systems["shrota_tiny_v8"]["metrics"]["slr54"])
        self.assertIsNotNone(systems["shrota_tiny_v8"]["metrics"]["iv_text"])
        self.assertIsNotNone(systems["shrota_tiny_v8"]["metrics"]["iv_official"])

        # Competitor iv_text in benchmarks.json matches model_tiny_v8/bench.json (rounded to 1 decimal)
        shruti_bench = tb["others_same_normaliser"]["Shruti (Udgam, ~29 MB)"]
        ic_bench = tb["others_same_normaliser"]["IndicConformer-ne int8 (much larger)"]
        self.assertEqual(systems["shruti"]["metrics"]["iv_text"], round(shruti_bench["IndicVoices valid (2,181-clip text-disjoint)"], 1))
        self.assertEqual(systems["indic_conformer"]["metrics"]["iv_text"], round(ic_bench["IndicVoices valid (2,181-clip text-disjoint)"], 1))

        # No dangling model/bench.json references
        for s in b["systems"]:
            self.assertNotIn("model/bench.json", s["evidence"])


if __name__ == "__main__":
    unittest.main()
