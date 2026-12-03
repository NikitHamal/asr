#!/bin/bash
# Wait for a student run to exit, then: frozen-test eval (offline + 320 ms) + ONNX FP32/INT8 export/parity + public HF push,
# then dev-only LM tuning (CTC prefix beam + n-gram shallow fusion) with a single frozen-test report.
#   bash scripts/finalize_kd.sh tiny_kd
RUN=${1:?run name}
export PYTHONPATH=/work/Shrota HF_HOME=/work/hf_cache PYTHONUNBUFFERED=1
[ -f /tmp/hf_token ] && export HF_TOKEN=$(cat /tmp/hf_token)
cd /work/Shrota
for i in $(seq 40); do pgrep -f "[c]onfigs/$RUN.json" >/dev/null && break; sleep 15; done   # let a (re)launching run appear first
while pgrep -f "[c]onfigs/$RUN.json" >/dev/null; do sleep 30; done
python3 scripts/final_eval_export.py --runs $RUN --push NikitHamal/shrota-v3 > /work/logs/final_$RUN.log 2>&1
python3 scripts/tune_lm.py --ckpt /work/runs/$RUN/best.pt --lm /work/shrota3/cache/lm3.gz --out /work/runs/lm_tune_$RUN.json > /work/logs/tune_lm_$RUN.log 2>&1
echo "FINALIZE_DONE $RUN $(date)" >> /work/logs/finalize_kd.out
