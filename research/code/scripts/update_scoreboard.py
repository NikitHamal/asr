import json, shutil, os
b = json.load(open("/work/release/scoreboard_base.json")) if os.path.exists("/work/release/scoreboard_base.json") else json.load(open("/work/release/scoreboard.json"))
if not os.path.exists("/work/release/scoreboard_base.json"):
    shutil.copy("/work/release/scoreboard.json", "/work/release/scoreboard_base.json")
ev = json.load(open("/work/release/pro/lm_eval.json"))
g = {sp: [v["greedy"]["wer"], v["greedy"]["cer"]] for sp, v in ev["test"].items()}
bm = {sp: [v["beam_pruned_lm"]["wer"], v["beam_pruned_lm"]["cer"]] for sp, v in ev["test"].items()}
oi = {sp: v["onnx_int8_subset"]["greedy"]["wer"] for sp, v in ev["test"].items()}
mine = [{"name": "Shrota-Pro + 3-gram beam (browser build)", "size": "219 M · 222 MB int8", "note": "8-layer w2v-BERT-2.0 student, in-browser; int8-ONNX greedy WER on subset %s" % oi, "res": bm, "mine": True},
        {"name": "Shrota-Pro greedy (fp32)", "size": "219 M", "note": "same weights, no LM", "res": g, "mine": True}]
b["rows"] = mine + b["rows"]
json.dump(b, open("/work/release/scoreboard.json", "w"), ensure_ascii=False, indent=1)
shutil.copy("/work/release/scoreboard.json", "/work/release/pro/bench.json")
print(json.dumps(mine, ensure_ascii=False)[:800])
