#!/bin/bash
# ONE COMMAND to resurrect the whole Shrota-Pro autopilot on a brand-new GPU box (box reaped / HTTP 410 "Gone").
#
#   # prerequisites on the box: /tmp/hf_token and /tmp/gitenv.sh (GIT_ASKPASS helper) and /tmp/molab_{url,token} (for keepalive)
#   GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0 git clone https://github.com/NikitHamal/Shrota /work/Shrota
#   bash /work/Shrota/scripts/box/bootstrap_fresh.sh
#
# Everything is detached + idempotent: re-running it is always safe (finished steps are skipped, downloads/training resume).
# NOTE: written without access to a live box -- the individual stages are the tested scripts of sprints 5-7; only this glue is new.
#
# What it does
#   1. env + pip deps + GPU preflight
#   2. restores checkpoints from the PUBLIC HF repo NikitHamal/shrota-pro-ckpt (teacher, t24, t24b ...) and the matching stage markers
#   3. detached `prep_chain.sh`: base cache (OpenSLR-54 + FLEURS + CV17, leak-free) -> IndicVoices v1/v2/v4/v5 download+prep+merge
#      -> assert every leak check == 0 -> LM -> starts scripts/box/supervisor.sh (keepalive, ckpt_sync, iv3 prep, pipeline.sh)
set -u
export GIT_ASKPASS=/tmp/gitenv.sh GIT_TERMINAL_PROMPT=0
W=/work; mkdir -p $W/logs $W/runs $W/stages $W/release $W/export $W/data/iv_official $W/shrota3 $W/hf_cache
cd $W/Shrota || { echo "clone the repo to /work/Shrota first"; exit 1; }
[ -f /tmp/hf_token ] || { echo "/tmp/hf_token missing"; exit 1; }
export PYTHONPATH=$W/Shrota:$W/Shrota/scripts HF_HOME=$W/hf_cache PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /tmp/hf_token)
L=$W/logs
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee -a $L/bootstrap.log
pip -q install sentencepiece soundfile librosa onnx onnxruntime jiwer transformers huggingface_hub pyarrow pytest accelerate 2>&1 | tail -1
cp scripts/box/pdl.py $W/pdl.py

# --- 2. restore checkpoints (fp16 on HF; trainer resumes weights+step with a fresh optimizer) ---------------------
python3 - <<'PY' 2>&1 | tee -a $L/bootstrap.log
import os, shutil
from huggingface_hub import hf_hub_download, list_repo_files
RID = "NikitHamal/shrota-pro-ckpt"; tok = open("/tmp/hf_token").read().strip()
have = set(list_repo_files(RID, token=tok))
for f in ["teacher/last.pt", "teacher/best.pt", "t24/best.pt", "t24/last.pt", "t24b/last.pt", "t24b/best.pt",
          "t16a/best.pt", "t16a/last.pt", "t16b/best.pt", "t16b/last.pt"]:
    dst = f"/work/runs/{f}"
    if f in have and not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        p = hf_hub_download(RID, f, token=tok, local_dir="/work/_hfdl"); shutil.move(p, dst); print("restored", f)
PY
# stage markers: a finished stage must not be redone. (Evals are cheap and re-run automatically.)
[ -f $W/runs/t24/best.pt ] && touch $W/stages/t24_train.done
[ -f $W/runs/t16a/best.pt ] && [ -f $W/runs/t16a/last.pt ] && echo "t16a ckpt exists -> its stages re-run only if not marked (cheap eval/export)"

# --- 3. detached prep chain, then the self-healing supervisor ------------------------------------------------------
cat > $W/prep_chain.sh <<'EOS'
#!/bin/bash
export PYTHONPATH=/work/Shrota:/work/Shrota/scripts HF_HOME=/work/hf_cache PYTHONUNBUFFERED=1 HF_TOKEN=$(cat /tmp/hf_token)
cd /work/Shrota; L=/work/logs; C0=/work/shrota3/cache; C1=/work/shrota3/cache_iv; IV=/work/data/iv_official; B=scripts/box
BASE=https://iv-release.objectstore.e2enetworks.net/dmu_release
say(){ echo "$(date -u +%H:%M:%S) $*" | tee -a $L/prep_chain.out; }
# heartbeat first: the platform reaps idle boxes
pgrep -f "[k]eepalive.sh" >/dev/null || setsid nohup bash $B/keepalive.sh >/dev/null 2>&1 < /dev/null &
# (a) start the IndicVoices downloads right away (network-bound, runs while the base cache is built)
for v in v1 v2 v4 v5; do
  pgrep -f "[p]dl.py .*${v}_Nepali" >/dev/null || setsid nohup python3 /work/pdl.py $BASE/${v}_Nepali_train.tgz 0 $IV/${v}_Nepali_train.tgz 12 >> $L/pdl_$v.log 2>&1 < /dev/null &
done
# (b) base leak-free cache (SLR54 + FLEURS + CV17), CMVN + SentencePiece
if [ ! -f $C0/manifest.jsonl ]; then
  python3 scripts/prefetch_data.py --root /work/shrota3/raw --only fleurs cv17 slr54 >> $L/prep.log 2>&1 &&
  python3 scripts/build_shards.py --raw /work/shrota3/raw --out $C0 >> $L/prep.log 2>&1 || { say "base cache FAILED"; exit 1; }
fi
[ -f $C0/cmvn.json ] || python3 scripts/prep_features.py --cache $C0 >> $L/prep.log 2>&1
python3 - <<'PY' || { say "BASE LEAK CHECK FAILED - abort"; exit 1; }
import json; a = json.load(open('/work/shrota3/cache/data_audit.json')); lc = a.get('leak_checks', a)
print(json.dumps(lc)); assert all(v == 0 for v in lc.values() if isinstance(v, (int, float))), lc
PY
say "base cache ok (leak checks 0)"
# (c) IndicVoices: wait for archives, prepare (speaker-disjoint train/dev/test), merge, assert leak checks == 0
if [ ! -f $C1/iv_audit.json ]; then
  while pgrep -f "[p]dl.py" >/dev/null; do sleep 60; done          # v3 is handled later by iv3_prep.sh (train-only)
  for v in v1 v2 v4 v5; do [ -f $IV/${v}_Nepali_train.tgz ] || { say "archive $v missing -> retry download"; python3 /work/pdl.py $BASE/${v}_Nepali_train.tgz 0 $IV/${v}_Nepali_train.tgz 12 >> $L/pdl_$v.log 2>&1; }; done
  python3 scripts/prepare_indicvoices.py --archives $IV/v1_Nepali_train.tgz $IV/v2_Nepali_train.tgz $IV/v4_Nepali_train.tgz $IV/v5_Nepali_train.tgz --out $C1 >> $L/ivprep_all.log 2>&1 || { say "IV prep FAILED"; exit 1; }
  python3 scripts/merge_corpus.py >> $L/ivprep_merge.log 2>&1 || { say "merge FAILED"; exit 1; }
fi
python3 - <<'PY' || { say "IV LEAK CHECK FAILED - abort (no training on a leaky cache)"; exit 1; }
import json; a = json.load(open('/work/shrota3/cache_iv/iv_audit.json')); print(json.dumps(a['leak_checks']))
assert all(v == 0 for v in a['leak_checks'].values()), a['leak_checks']
PY
say "IV cache ok (all leak checks 0)"
[ -f /work/lm.json.gz ] || python3 $B/make_lm.py --cache $C1 --out /work/lm.json.gz >> $L/prep.log 2>&1
[ -f /work/bench_extra.json ] || echo '[]' > /work/bench_extra.json
# (d) autopilot: keepalive + ckpt_sync (HF) + iv3 prep + pipeline.sh, auto-restarted every 60 s
pgrep -f "[s]upervisor.sh" >/dev/null || setsid nohup bash $B/supervisor.sh >> $L/supervisor.out 2>&1 < /dev/null &
say "supervisor started -> pipeline running"
EOS
chmod +x $W/prep_chain.sh
pgrep -f "[p]rep_chain.sh" >/dev/null || setsid nohup bash $W/prep_chain.sh >> $L/prep_chain.out 2>&1 < /dev/null &
echo "bootstrap launched. Follow:  tail -f $L/prep_chain.out   (later: $L/chain.out, $L/supervisor.log, $L/current.log)"
