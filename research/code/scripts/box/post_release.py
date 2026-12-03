#!/usr/bin/env python3
"""post_release.py bench --t24 JSON            -> /work/bench_extra.json (baseline rows for the scoreboard)
   post_release.py publish --rel DIR [--name N] -> dashboard files (/work/release/pro_samples.json, scoreboard.json), best.json, HF upload"""
import argparse, base64, json, os, sys

ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["bench", "publish"])
ap.add_argument("--t24"); ap.add_argument("--rel"); ap.add_argument("--name", default="")
a = ap.parse_args()
if a.cmd == "bench":
    t = json.load(open(a.t24)); cell = lambda d: {k: [d[k]["wer"], d[k]["cer"]] for k in d}
    rows = [{"name": "w2v-BERT-2.0 24-layer (ours, greedy)", "note": "same training data · server-size", "size": "~600 MB int8", "res": cell(t)},
            {"name": "Shrota-Fast (previous, 18.8 M) + LM", "note": "clean-corpus model, shipped before", "size": "21 MB int8",
             "res": {"test_slr54": [34.99, 21.94], "test_fleurs": [36.71, 14.16], "test_cv17": [42.99, 14.47]}},
            {"name": "MMS-1b-all (zero-shot)", "note": "Meta, 1 B params", "size": "~1 GB",
             "res": {"test_slr54": [73.23, 40.08], "test_fleurs": [31.29, 8.53], "test_cv17": [52.75, 16.42]}},
            {"name": "Whisper-large-v3 (zero-shot)", "note": "OpenAI", "size": "~3 GB",
             "res": {"test_slr54": [98.0, 150.5], "test_fleurs": [89.8, 121.2], "test_cv17": [81.4, 113.9]}}]
    json.dump(rows, open("/work/bench_extra.json", "w"), ensure_ascii=False); print("bench_extra written")
else:
    r = a.rel.rstrip("/") + "/"; s = json.load(open(r + "samples.json"))["samples"]
    out = [{"split": x["split"], "ref": x["ref"], "deva": x["beam"], "roman": x["rom_standard"], "roman_casual": x["rom_casual"],
            "wav_b64": base64.b64encode(open(r + x["file"], "rb").read()).decode()} for x in s]
    json.dump(out, open("/work/release/pro_samples.json", "w"), ensure_ascii=False)
    json.dump(json.load(open(r + "bench.json")), open("/work/release/scoreboard.json", "w"), ensure_ascii=False)
    ev = json.load(open(r + "lm_eval.json"))["test"]; m = sum(v["beam_lm"]["wer"] for v in ev.values()) / len(ev)
    bp = "/work/release/best.json"; prev = json.load(open(bp))["metric"] if os.path.exists(bp) else 1e9
    if m < prev:
        json.dump({"dir": a.rel, "metric": m, "name": a.name}, open(bp, "w"))
    print(f"published {a.rel} metric={m:.2f} (best so far {min(m, prev):.2f})")
    if os.environ.get('NO_HF'): sys.exit(0)
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=open("/tmp/hf_token").read().strip()); rid = "NikitHamal/shrota-pro-ckpt"
        api.create_repo(rid, private=False, exist_ok=True)
        api.upload_folder(folder_path=a.rel, repo_id=rid, path_in_repo=f"release/{a.name or os.path.basename(a.rel.rstrip('/'))}",
                          ignore_patterns=["samples/*"])
        print("hf release uploaded")
    except Exception as e:
        print("hf upload failed:", str(e)[:200])
