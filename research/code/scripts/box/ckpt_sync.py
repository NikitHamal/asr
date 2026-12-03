#!/usr/bin/env python3
"""Every 10 min: upload changed last.pt/best.pt (fp16, atomic-safe) of every run to PUBLIC HF repo NikitHamal/shrota-pro-ckpt + log tails.
Squashes repo history every 8 uploads so old LFS versions don't pile up. Nothing is ever deleted locally."""
import os, sys, time, glob, json
import torch
from huggingface_hub import HfApi
tok = open("/tmp/hf_token").read().strip(); api = HfApi(token=tok); RID = "NikitHamal/shrota-pro-ckpt"
api.create_repo(RID, private=False, exist_ok=True)
seen = {}; n = 0
while True:
    try:
        for p in sorted(glob.glob("/work/runs/*/last.pt") + glob.glob("/work/runs/*/best.pt")):
            st = os.stat(p); key = (st.st_mtime, st.st_size)
            if seen.get(p) == key or time.time() - st.st_mtime < 30:
                continue
            run, fn = p.split("/")[-2:]
            try:
                s = torch.load(p, map_location="cpu", weights_only=False)
                s["model"] = {k: (v.half() if v.is_floating_point() else v) for k, v in s["model"].items()}
                tmp = f"/tmp/sync_{run}_{fn}"; torch.save(s, tmp)
                api.upload_file(path_or_fileobj=tmp, path_in_repo=f"{run}/{fn}", repo_id=RID,
                                commit_message=f"{run}/{fn} step={s.get('step')}")
                os.remove(tmp); seen[p] = key; n += 1
                print(time.strftime("%H:%M:%S"), "uploaded", run, fn, "step", s.get("step"), flush=True)
            except Exception as e:
                print("sync fail", p, str(e)[:200], flush=True)
        for lg in glob.glob("/work/logs/*.log"):
            if os.path.getsize(lg) < 5_000_000:
                try: api.upload_file(path_or_fileobj=lg, path_in_repo="logs/" + os.path.basename(lg), repo_id=RID)
                except Exception: pass
        if n and n % 8 == 0:
            try: api.super_squash_history(RID); print("squashed", flush=True)
            except Exception as e: print("squash fail", str(e)[:100], flush=True)
            n += 1
    except Exception as e:
        print("loop err", str(e)[:200], flush=True)
    time.sleep(600)
