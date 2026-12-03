#!/usr/bin/env python3
"""IndicVoices v3 -> cache_iv3 (train-only extension; frozen dev/test untouched).
All v3 clips of dev/test-hash speakers are DROPPED (never added to eval sets), v3 train clips whose text appears in any eval text are dropped.
Writes cache_iv3/{manifest.jsonl,iv3_audit.json} and READY only if every leak check == 0 and the frozen dev/test id sets are identical to cache_iv."""
import json, os, sys
from pathlib import Path
sys.path.insert(0, "/work/Shrota"); sys.path.insert(0, "/work/Shrota/scripts")
from scripts.prepare_indicvoices import process_archive
V3 = Path("/work/data/iv_official/v3_Nepali_train.tgz"); TMP = Path("/work/shrota3/cache_iv3_raw")
OUT = Path("/work/shrota3/cache_iv3"); BASE = Path("/work/shrota3/cache_iv")
TMP.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
rows3 = process_archive(V3, TMP)
base = [json.loads(x) for x in (BASE / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
eval_splits = lambda s: s.startswith("dev") or s.startswith("test")
blocked = {r["text"] for r in base if eval_splits(r["split"])}
cnt = {"train": 0, "dropped_evalspk": 0, "dropped_text": 0}
for r in rows3:
    if r["split"] in ("dev_iv", "test_iv", "excluded_text_overlap"):
        r["split"] = "excluded_v3_evalspk"; cnt["dropped_evalspk"] += 1
    elif r["text"] in blocked:
        r["split"] = "excluded_text_overlap"; cnt["dropped_text"] += 1
    else:
        cnt["train"] += 1
rows = base + rows3
for src in list(BASE.glob("*.npy")) + list(TMP.glob("*.npy")) + [p for ext in ("*.model", "*.vocab") for p in BASE.glob(ext)] + [BASE / "cmvn.json"]:
    dst = OUT / src.name
    if not (dst.exists() or dst.is_symlink()):
        os.symlink(os.path.realpath(src), dst)
(OUT / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
tr = [r for r in rows if r["split"] == "train"]; ev = [r for r in rows if eval_splits(r["split"])]
f = lambda rs, k: {r[k] for r in rs}
frozen = lambda rs: sorted(r["id"] for r in rs if eval_splits(r["split"]))
checks = {
    "speaker_overlap_train_vs_dev_test": len(f(tr, "spk") & f(ev, "spk")),
    "text_overlap_train_vs_dev_test": len(f(tr, "text") & f(ev, "text")),
    "frozen_dev_test_changed_vs_cache_iv": int(frozen(rows) != frozen(base)),
    "v3_train_rows_in_eval_text": sum(1 for r in rows3 if r["split"] == "train" and r["text"] in blocked),
}
hours = lambda rs: round(sum(r["dur"] for r in rs) / 3600, 2)
audit = {"v3": cnt, "train_hours_total": hours(tr), "train_clips_total": len(tr), "train_hours_v3": hours([r for r in tr if r["id"].startswith("iv_v3")]), "leak_checks": checks}
(OUT / "iv3_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8"); print(json.dumps(audit, indent=1))
if all(v == 0 for v in checks.values()):
    (OUT / "READY").write_text("ok"); print("IV3 READY")
else:
    print("IV3 LEAK CHECK FAILED"); sys.exit(1)
