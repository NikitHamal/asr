#!/bin/bash
# wait for the v3 archive (restarting the resumable downloader if it died), then build cache_iv3. logs: /work/logs/iv3_prep.log
export PYTHONPATH=/work/Shrota HF_HOME=/work/hf_cache PYTHONUNBUFFERED=1
cd /work/Shrota; F=/work/data/iv_official/v3_Nepali_train.tgz; SZ=36141569930
[ -f /work/shrota3/cache_iv3/READY ] && exit 0
while [ "$(stat -c %s $F 2>/dev/null || echo 0)" -lt $SZ ]; do
  pgrep -f "[p]dl.py .*v3_Nepali" >/dev/null || setsid nohup python3 /work/pdl.py https://iv-release.objectstore.e2enetworks.net/dmu_release/v3_Nepali_train.tgz $SZ $F 12 >> /work/logs/pdl_v3.log 2>&1 < /dev/null &
  sleep 30
done
python3 scripts/box/iv3_prep.py >> /work/logs/iv3_prep.log 2>&1
