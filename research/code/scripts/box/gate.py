#!/usr/bin/env python3
"""gate.py REL_DIR -> exit 0 if this release should be shipped to the public site.
Metric = mean beam+LM WER over all frozen test sets in lm_eval.json (incl. test_iv).
First ship: legacy 3-set mean must beat the previous Fast browser model (35.8). Later ships: must beat the shipped metric by >= 0.3."""
import json, os, sys
rel = sys.argv[1]
ev = json.load(open(f"{rel}/lm_eval.json"))["test"]
m = sum(v["beam_lm"]["wer"] for v in ev.values()) / len(ev)
leg = [ev[k]["beam_lm"]["wer"] for k in ("test_slr54", "test_fleurs", "test_cv17") if k in ev]
legm = sum(leg) / len(leg)
sp = "/work/release/shipped.json"
if os.path.exists(sp):
    prev = json.load(open(sp))["metric"]; ok = m <= prev - 0.3
    print(f"gate: metric {m:.2f} vs shipped {prev:.2f} -> {'SHIP' if ok else 'skip'}")
else:
    ok = legm < 35.83
    print(f"gate: legacy mean {legm:.2f} vs Fast 35.83 -> {'SHIP' if ok else 'skip'}")
json.dump({"candidate": rel, "metric": m, "legacy": legm}, open("/work/release/last_gate.json", "w"))
sys.exit(0 if ok else 1)
