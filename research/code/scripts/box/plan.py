#!/usr/bin/env python3
"""plan.py IDX ICON TEXT -> update /work/release/plan.json (read by the MoLab dashboard)."""
import json, os, sys
p = "/work/release/plan.json"
d = json.load(open(p)) if os.path.exists(p) else {}
d[str(int(sys.argv[1]))] = [sys.argv[2], sys.argv[3]]
os.makedirs(os.path.dirname(p), exist_ok=True)
json.dump(d, open(p, "w"))
