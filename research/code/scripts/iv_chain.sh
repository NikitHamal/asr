#!/bin/bash
# IndicVoices-Nepali breakthrough chain: wait downloads -> prep -> leak audit -> merge -> train (fine-tune base_kd, CTC on gold IV + KD on old clips)
# -> frozen eval (incl. test_iv) -> ONNX -> LM.  Detached; every stage logged under /work/logs/ivchain_*.log
export PYTHONPATH=/work/Shrota HF_HOME=/work/hf_cache PYTHONUNBUFFERED=1
[ -f /tmp/hf_token ] && export HF_TOKEN=$(cat /tmp/hf_token)
cd /work/Shrota
IV=/work/data/iv_official; OUT=/work/shrota3/cache_iv; L=/work/logs
say(){ echo "$(date -u +%H:%M:%S) $*" | tee -a $L/ivchain.out; }
waitfile(){ f=$1; min=$2; for i in $(seq 720); do
    sz=$(stat -c %s $f 2>/dev/null || echo 0); sleep 30; sz2=$(stat -c %s $f 2>/dev/null || echo 0)
    [ "$sz" = "$sz2" ] && [ "$sz2" -ge "$min" ] && return 0; done; return 1; }
say "chain start"
for v in v1 v2; do
  ( min=21500000000; [ $v = v2 ] && min=34500000000
    if waitfile $IV/${v}_Nepali_train.tgz $min; then say "$v download complete"
      python3 scripts/prepare_indicvoices.py --archives $IV/${v}_Nepali_train.tgz --out $OUT > $L/ivchain_prep_$v.log 2>&1 && say "$v prep ok" || say "$v prep FAILED"
    else say "$v download incomplete/timeout"; fi ) &
done
wait
python3 scripts/prepare_indicvoices.py --archives $IV/v1_Nepali_train.tgz $IV/v2_Nepali_train.tgz $IV/v4_Nepali_train.tgz $IV/v5_Nepali_train.tgz --out $OUT > $L/ivchain_prep_all.log 2>&1 || { say "final prep FAILED"; exit 1; }
python3 scripts/merge_corpus.py > $L/ivchain_merge.log 2>&1 || { say "merge FAILED"; exit 1; }
python3 - <<'PY' || { say "LEAK CHECK FAILED - abort"; exit 1; }
import json,sys
a=json.load(open('/work/shrota3/cache_iv/iv_audit.json')); print(json.dumps(a,indent=1))
assert all(v==0 for v in a['leak_checks'].values()), a['leak_checks']
PY
say "leak checks all 0; stopping exploratory runs (SIGTERM = checkpoint + exit) to give IV run the GPU"
for pid in $(pgrep -f "[s]hrota3.train --config configs/(char_base_kd|base256_kd|wide_kd)"); do
  pp=$(ps -o ppid= -p $pid | tr -d ' '); if ! ps -o args= -p $pp | grep -q 'shrota3.train'; then kill -TERM $pid; say "TERM $pid"; fi; done
sleep 45
( python3 scripts/build_lm.py --cache $OUT --out /work/shrota3/cache/lm4.gz --text-parquet '/work/shrota3/text/*.parquet' --text-col Article --max-sent 3000000 > $L/ivchain_lm.log 2>&1 ) &
say "train iv_base"
python3 -m shrota3.train --config configs/iv_base.json --out /work/runs/iv_base > $L/ivchain_train.log 2>&1
say "train finished"
python3 scripts/eval_v3.py --ckpt /work/runs/iv_base/best.pt --cache $OUT --splits test_slr54 test_fleurs test_cv17 test_iv --out /work/runs/iv_base_eval_greedy.json > $L/ivchain_eval.log 2>&1
python3 -m shrota3.export --ckpt /work/runs/iv_base/best.pt --out /work/export/iv_base --name shrota3_iv_base > $L/ivchain_export.log 2>&1
wait
python3 scripts/tune_lm.py --ckpt /work/runs/iv_base/best.pt --cache $OUT --lm /work/shrota3/cache/lm4.gz --out /work/runs/lm_tune_iv_base.json > $L/ivchain_tune.log 2>&1
say "CHAIN DONE"
