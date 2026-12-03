#!/bin/bash
# GPU time-slicing starves the flagship run, so: tiny_kd runs alone (TLM jobs SIGSTOPped by EXACT pid),
# then TLM jobs are resumed and base_kd (resumable) is relaunched alongside them.
#   bash scripts/orchestrate_after_tiny.sh <tlm_pid>...
PIDS="$@"
while pgrep -f "[c]onfigs/tiny_kd.json" >/dev/null; do sleep 20; done
for p in $PIDS; do kill -CONT $p 2>/dev/null; done
cd /work/Shrota
setsid nohup bash scripts/finalize_kd.sh base_kd > /dev/null 2>&1 < /dev/null &
bash scripts/gpu_launch.sh base_kd >> /work/logs/base_kd.out 2>&1
