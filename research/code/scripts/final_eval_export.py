#!/usr/bin/env python3
"""Frozen-test evaluation (offline + 320 ms streaming) + ONNX FP32/INT8 export with parity + public HF push.

    python scripts/final_eval_export.py --runs tiny base --ckpt-name best.pt [--push NikitHamal/shrota-v3]
Writes /work/runs/shrota_test.json (dashboard), /work/export/<run>/ (ONNX + *_export.json), reports/test_results_<run>.json.
Test sets are the frozen test_slr54 / test_fleurs / test_cv17 (never trained on, speaker+sentence disjoint).
"""
import argparse, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
from shrota.features import LogMelExtractor
from shrota3.data import ShardStore, read_manifest
from shrota3.export import export, load_model
from shrota3.tokenizer import SpmTokenizer
from shrota3.train import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=["tiny", "base"])
ap.add_argument("--ckpt-name", default="best.pt")
ap.add_argument("--cache", default="/work/shrota3/cache")
ap.add_argument("--push", default=None)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rows = read_manifest(f"{a.cache}/manifest.jsonl")
store = ShardStore(a.cache)
tok = SpmTokenizer(f"{a.cache}/spm512.model")
fe = LogMelExtractor().to(dev)
st = json.load(open(f"{a.cache}/cmvn.json")); fe.set_cmvn(torch.tensor(st["mean"]), torch.tensor(st["std"])); fe.eval()
allres = json.load(open("/work/runs/shrota_test.json")) if os.path.exists("/work/runs/shrota_test.json") else {}
for run in a.runs:
    ck = f"/work/runs/{run}/{a.ckpt_name}"
    if not os.path.exists(ck):
        print("skip", run); continue
    m = load_model(ck, str(dev), sdpa=True).to(dev)
    step = torch.load(ck, map_location="cpu", weights_only=False).get("step")
    res = {}
    for sp in ("test_slr54", "test_fleurs", "test_cv17"):
        rr = [r for r in rows if r["split"] == sp]
        off, _ = evaluate(m, fe, tok, rr, store, dev, 0, bf16=False)
        stm, _ = evaluate(m, fe, tok, rr, store, dev, 8, bf16=False)
        res[sp] = {**off, "wer_stream320ms": stm["wer"], "cer_stream320ms": stm["cer"], "n": len(rr)}
        print(f"[{run}@{step}] {sp}: offline WER {off['wer']} CER {off['cer']} lenient {off['wer_lenient']} | 320ms WER {stm['wer']} CER {stm['cer']}", flush=True)
    m = m.cpu().eval()
    info = export(m, f"/work/export/{run}", f"shrota3_{run}")
    print(run, json.dumps(info), flush=True)
    res["_export"] = info; res["_step"] = step
    allres[f"Shrota-{run} (offline greedy, step {step})"] = {k: v for k, v in res.items() if k.startswith("test_")}
    json.dump(allres, open("/work/runs/shrota_test.json", "w"), indent=1, ensure_ascii=False)
    (ROOT / "reports").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "reports" / f"test_results_{run}.json", "w"), indent=1, ensure_ascii=False)
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi(token=open("/tmp/hf_token").read().strip())
        api.create_repo(a.push, private=False, exist_ok=True)
        for f in (Path(f"/work/export/{run}")).glob("*"):
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{run}/export/{f.name}", repo_id=a.push)
        api.upload_file(path_or_fileobj=ck, path_in_repo=f"{run}/{a.ckpt_name}", repo_id=a.push)
        api.upload_file(path_or_fileobj=str(ROOT / "reports" / f"test_results_{run}.json"), path_in_repo=f"{run}/test_results.json", repo_id=a.push)
print("FINAL_EVAL_DONE")
