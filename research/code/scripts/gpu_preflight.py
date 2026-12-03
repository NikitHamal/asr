#!/usr/bin/env python3
"""30-second GPU preflight: GPU visible, bf16 ok, cache present + leak gates green, tokenizer/CMVN ok, HF reachable, step-time probe."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch

cache = Path(sys.argv[1] if len(sys.argv) > 1 else "/work/shrota3/cache")
ok = True
def chk(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)

chk("cuda available", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(CPU box)")
if torch.cuda.is_available():
    chk("bf16 supported", torch.cuda.is_bf16_supported())
for f in ("manifest.jsonl", "cmvn.json", "spm512.model", "data_audit.json"):
    chk(f"cache/{f}", (cache / f).exists())
if (cache / "data_audit.json").exists():
    lk = json.load(open(cache / "data_audit.json"))["leak_checks"]
    chk("leak gates all zero", all(v == 0 for v in lk.values()), str(lk))
try:
    from huggingface_hub import HfApi
    t = os.environ.get("HF_TOKEN") or (open("/tmp/hf_token").read().strip() if os.path.exists("/tmp/hf_token") else None)
    chk("HF token valid", bool(t) and HfApi(token=t).whoami()["name"])
except Exception as e:
    chk("HF token valid", False, type(e).__name__)
if torch.cuda.is_available():
    from shrota3.model import ShrotaCTC, make_config
    m = ShrotaCTC(make_config("base", 512)).cuda(); x = torch.randn(48, 1000, 80, device="cuda"); L = torch.full((48,), 1000, device="cuda")
    tg = torch.randint(1, 512, (48 * 40,), device="cuda"); tl = torch.full((48,), 40, device="cuda")
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    for i in range(6):
        if i == 2: torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = m.loss(x, L, tg, tl)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); dt = (time.time() - t0) / 4
    chk("base step probe (48x10s)", dt < 5, f"{dt:.3f}s/step -> {480/dt/3600:.0f} audio-h per wall-h")
print("PREFLIGHT_OK" if ok else "PREFLIGHT_FAILED")
sys.exit(0 if ok else 1)
