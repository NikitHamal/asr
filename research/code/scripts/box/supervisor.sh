#!/bin/bash
# Self-healing: every 60 s make sure keepalive, ckpt_sync, iv3_prep and the pipeline are running (until ALL_DONE). logs: /work/logs/supervisor.log
cd /work/Shrota; L=/work/logs; ST=/work/stages; mkdir -p $ST
start(){ setsid nohup "$@" >> $L/supervisor_children.log 2>&1 < /dev/null & }
while true; do
  pgrep -f "[k]eepalive.sh" >/dev/null || { echo "$(date -u +%T) restart keepalive" >> $L/supervisor.log; start bash scripts/box/keepalive.sh; }
  pgrep -f "[c]kpt_sync.py" >/dev/null || { echo "$(date -u +%T) restart ckpt_sync" >> $L/supervisor.log; start python3 scripts/box/ckpt_sync.py; }
  [ -f /work/shrota3/cache_iv3/READY ] || pgrep -f "[i]v3_prep" >/dev/null || { echo "$(date -u +%T) restart iv3_prep" >> $L/supervisor.log; start bash scripts/box/iv3_prep.sh; }
  [ -f $ST/ALL_DONE ] || pgrep -f "[p]ipeline.sh" >/dev/null || { echo "$(date -u +%T) restart pipeline" >> $L/supervisor.log; start bash scripts/box/pipeline.sh; }
  sleep 60
done
