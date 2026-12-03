#!/bin/bash
# ONE COMMAND for the GPU box.   bash scripts/gpu_launch.sh [tiny|small|base|large|teacher|all] 
# Everything is idempotent + resumable: re-run the same command after any interruption / box reap.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD HF_HOME=${HF_HOME:-/work/hf_cache} PYTHONUNBUFFERED=1
W=${W:-/work/shrota3}; CACHE=$W/cache; RUNS=${RUNS:-/work/runs}; LOGS=$W/logs
WHAT=${1:-base}
mkdir -p $W/raw $CACHE $RUNS $LOGS
[ -f /tmp/hf_token ] && export HF_TOKEN=$(cat /tmp/hf_token)
PY=${PY:-python3}
pip -q install sentencepiece soundfile librosa onnx onnxruntime jiwer transformers huggingface_hub pyarrow pytest 2>&1 | tail -1 || true

if [ ! -f $CACHE/manifest.jsonl ]; then            # ~3 min: download (16 s on HF) + decode + audit
  $PY scripts/prefetch_data.py --root $W/raw --only fleurs cv17 slr54
  $PY scripts/build_shards.py --raw $W/raw --out $CACHE
fi
[ -f $CACHE/cmvn.json ] || $PY scripts/prep_features.py --cache $CACHE
$PY -m pytest -q tests/test_v3.py                  # must be green before burning GPU hours
$PY scripts/gpu_preflight.py $CACHE

run_student() { $PY -m shrota3.train --config configs/$1.json --out $RUNS/$1 --resume hf --set "data_root=\"$CACHE\"" "manifest=\"$CACHE/manifest.jsonl\"" "cmvn=\"$CACHE/cmvn.json\"" "spm=\"$CACHE/spm512.model\"" 2>&1 | tee -a $LOGS/$1.log; }
case $WHAT in
  teacher) $PY scripts/teacher_w2vbert_ctc.py train --cache $CACHE --out $RUNS/teacher --max-steps 12000 2>&1 | tee -a $LOGS/teacher.log ;;
  all)     run_student base; $PY scripts/teacher_w2vbert_ctc.py train --cache $CACHE --out $RUNS/teacher 2>&1 | tee -a $LOGS/teacher.log; run_student tiny ;;
  *)       run_student $WHAT ;;
esac
