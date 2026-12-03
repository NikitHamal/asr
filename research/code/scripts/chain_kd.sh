#!/bin/bash
# Waits for teacher-target extraction, then starts the distilled tiny student (resumable: re-run is idempotent).
while [ ! -f /work/shrota3/cache/kd/kd_index.json ]; do sleep 30; done
cd "$(dirname "$0")/.."
echo "[chain] KD targets ready $(date)"; bash scripts/gpu_launch.sh tiny_kd >> /work/logs/tiny_kd.out 2>&1
