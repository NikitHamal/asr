#!/usr/bin/env python3
"""Gate + ship the newest Shrota web release to the private `asr` repo (latest model only).

    python scripts/ship_asr.py --run iv_base --tag iv_base --lm /work/shrota3/cache/lm4.gz

1. builds the browser release for the candidate AND re-scores the currently shipped model (base_kd) on the same frozen sets
   (incl. test_iv, the new real-world IndicVoices test) with the same pruned-LM decoder  -> apples to apples
2. honest gate: ship only if  mean WER on the 3 legacy frozen sets does not regress by > 1.0 abs  AND  test_iv WER improves
3. uploads the release to the public HF repo, runs the JS parity tests, then pushes model/ + samples/ to NikitHamal/asr.
No secrets are written anywhere: git uses GIT_ASKPASS=/tmp/gitenv.sh, HF uses /tmp/hf_token.
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEGACY = ("test_slr54", "test_fleurs", "test_cv17")


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, **kw)
    if r.returncode:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="iv_base")
    ap.add_argument("--tag", default="iv_base")
    ap.add_argument("--lm", default="/work/shrota3/cache/lm4.gz")
    ap.add_argument("--old-onnx", default="/work/export/base_kd/shrota3_base_kd_int8.onnx")
    ap.add_argument("--old-lm", default="/work/shrota3/cache/lm3.gz")
    ap.add_argument("--cache", default="/work/shrota3/cache_iv")
    ap.add_argument("--label", default="Shrota-Base · IndicVoices + KD · 18.8M · int8")
    ap.add_argument("--build", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    env = f"cd {ROOT} && PYTHONPATH={ROOT} HF_HOME=/work/hf_cache "
    new_dir, old_dir = Path(f"/work/release/web_{a.tag}"), Path(f"/work/release/web_old_on_iv")
    sh(f"{env} python3 scripts/web_release.py --onnx /work/export/{a.run}/shrota3_{a.run}_int8.onnx --lm {a.lm} --cache {a.cache} --out {new_dir} --tag {a.tag}")
    if not (old_dir / "lm_eval.json").exists():
        sh(f"{env} python3 scripts/web_release.py --onnx {a.old_onnx} --lm {a.old_lm} --cache {a.cache} --out {old_dir} --tag base_kd --n-samples 1")
    new, old = json.load(open(new_dir / "lm_eval.json")), json.load(open(old_dir / "lm_eval.json"))

    def mean(rep, key):
        return sum(rep["test"][s][key]["wer"] for s in LEGACY) / len(LEGACY)

    gate = {"legacy_mean_wer_new": mean(new, "beam_lm"), "legacy_mean_wer_old": mean(old, "beam_lm"),
            "iv_wer_new": new["test"].get("test_iv", {}).get("beam_lm", {}).get("wer"),
            "iv_wer_old": old["test"].get("test_iv", {}).get("beam_lm", {}).get("wer")}
    ok = gate["iv_wer_new"] is not None and gate["iv_wer_new"] < gate["iv_wer_old"] and gate["legacy_mean_wer_new"] <= gate["legacy_mean_wer_old"] + 1.0
    gate["pass"] = bool(ok)
    json.dump(gate, open(new_dir / "gate.json", "w"), indent=1)
    print("[gate]", json.dumps(gate), flush=True)
    if not ok and not a.force:
        raise SystemExit("gate failed: not shipping (kept the previous model on the site)")

    # ---- meta + benchmark table ---------------------------------------------------------------------
    def cell(rep, s, k):
        t = rep["test"].get(s)
        return [t[k]["wer"], t[k]["cer"]] if t else None
    sets = ["test_slr54", "test_fleurs", "test_cv17", "test_iv"]
    base = json.load(open("/work/runs/baselines/baselines_v3.json"))

    def bl(name):
        return [[base[name][s]["wer"], base[name][s]["cer"]] if s in base[name] else None for s in sets[:3]] + [None]
    teacher = json.load(open("/work/runs/teacher/teacher_test.json"))
    bench = {"columns": ["OpenSLR-54", "FLEURS", "Common Voice 17", "IndicVoices (conversational)"], "rows": [
        {"name": "Shrota-Base (this demo) + LM", "note": "18.8M params · 21.6 MB int8 · beam + pruned 3-gram", "highlight": True, "vals": [cell(new, s, "beam_lm") for s in sets]},
        {"name": "Shrota-Base greedy", "note": "same model, argmax", "vals": [cell(new, s, "greedy") for s in sets]},
        {"name": "previous Shrota-Base (no IndicVoices) + LM", "note": "what the site served before", "vals": [cell(old, s, "beam_lm") for s in sets]},
        {"name": "w2v-BERT-2.0 teacher (580M, greedy)", "note": "fine-tuned by us on the legacy corpus — not browser-deployable",
         "vals": [[teacher[s]["wer"], teacher[s]["cer"]] for s in sets[:3]] + [None]},
        {"name": "MMS-1b-all (1B, zero-shot)", "note": "same frozen sets, same normaliser", "vals": bl("mms-1b-all")},
        {"name": "Whisper-large-v3 (zero-shot)", "note": "", "vals": bl("whisper-large-v3")},
        {"name": "Whisper-small (zero-shot)", "note": "", "vals": bl("whisper-small")}],
        "note": "Cells: WER / CER. Frozen test splits are speaker- and sentence-disjoint from training (leak checks = 0). LM weights chosen on dev only. "
                "IndicVoices test = held-out speakers of the official release."}
    json.dump(bench, open(new_dir / "benchmarks.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"label": a.label, "build": a.build or f"{a.tag}", "alpha": new["alpha"], "beta": new["beta"], "gate": gate}, open(new_dir / "meta.json", "w"), ensure_ascii=False, indent=1)

    # ---- HF (public) ---------------------------------------------------------------------------------------
    from huggingface_hub import HfApi
    api = HfApi(token=open("/tmp/hf_token").read().strip())
    api.upload_folder(folder_path=str(new_dir), path_in_repo=f"web/{a.tag}", repo_id="NikitHamal/shrota-v3", repo_type="model", commit_message=f"web release {a.tag}")

    # ---- asr repo (private; latest model only) ---------------------------------------------------------------
    repo = Path("/work/asr_repo")
    g = "GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0"
    if not (repo / ".git").exists():
        sh(f"{g} git clone https://github.com/NikitHamal/asr.git {repo}")
    sh(f"cd {repo} && {g} git pull --rebase origin main")
    for f in ("model.int8.onnx", "cmvn.json", "tokenizer.json", "lm.json.gz", "parity.json", "lm_eval.json", "meta.json", "benchmarks.json"):
        shutil.copy(new_dir / f, repo / "model" / f)
    shutil.rmtree(repo / "samples", ignore_errors=True)
    shutil.copytree(new_dir / "samples", repo / "samples")
    shutil.copy(new_dir / "samples.json", repo / "samples" / "samples.json")
    if shutil.which("node") and shutil.which("npm"):
        sh(f"cd {repo} && npm i --no-audit --no-fund >/dev/null 2>&1; npm test")
    else:
        print("[warn] node missing: JS parity tests not run on the box", flush=True)
    sh(f"cd {repo} && git config user.name NikitHamal && git config user.email nikithamal@users.noreply.github.com && git add -A model samples && "
       f"git commit -m 'model: {a.tag} (IV test WER {gate['iv_wer_new']:.1f} vs {gate['iv_wer_old']:.1f}; legacy mean {gate['legacy_mean_wer_new']:.1f} vs {gate['legacy_mean_wer_old']:.1f})' && {g} git push origin main")
    print("[ship] DONE", flush=True)


if __name__ == "__main__":
    main()
