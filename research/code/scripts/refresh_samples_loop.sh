#!/bin/bash
# Keeps the dashboard's playable samples fresh: every 25 min rebuild samples.json from the latest best EMA checkpoint.
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD HF_HOME=/work/hf_cache
while true; do
  C=$(ls -t /work/runs/${RUN:-tiny_kd}/topk/ema_*.pt 2>/dev/null | head -1)
  # best = lowest WER encoded in the file name
  C=$(ls /work/runs/${RUN:-tiny_kd}/topk/ema_*.pt 2>/dev/null | sort -t_ -k3 | head -1)
  [ -n "$C" ] && python3 scripts/make_samples.py --ckpt "$C" --baseline mms-1b-all,whisper-small --n 10 --out /work/runs/samples.tmp && mv /work/runs/samples.tmp /work/runs/samples.json
  sleep 1500
done
