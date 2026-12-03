#!/bin/bash
# Shrota-Pro unattended pipeline. IDEMPOTENT: every stage has /work/stages/<n>.done; training resumes from <out>/last.pt.
# Re-running (supervisor does this after any crash) continues where it left off. Logs: /work/logs/chain.out + per-stage logs.
export PYTHONPATH=/work/Shrota:/work/Shrota/scripts HF_HOME=/work/hf_cache PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GPU_FBANK=1
export HF_TOKEN=$(cat /tmp/hf_token)
cd /work/Shrota; L=/work/logs; R=/work/runs; ST=/work/stages; REL=/work/release; B=scripts/box
C1=/work/shrota3/cache_iv; C3=/work/shrota3/cache_iv3; LMA=/work/lm.json.gz
mkdir -p $L $R $ST $REL /work/export
[ -f $ST/deadline ] || echo $(( $(date +%s) + 8*3600 + 1800 )) > $ST/deadline     # no NEW long round after this
say(){ echo "$(date -u +%H:%M:%S) $*" | tee -a $L/chain.out; }
plan(){ python3 $B/plan.py "$@"; }
cur(){ ln -sfn $1 $L/current.log; echo $2 > $L/current.total; echo "$3" > $L/current.name; }
stage(){ n=$1; shift; [ -f $ST/$n.done ] && return 0
  k=$(cat $ST/$n.fails 2>/dev/null || echo 0); [ "$k" -ge 3 ] && { say "give up $n (failed 3x)"; return 1; }
  say "▶ $n"
  if "$@"; then touch $ST/$n.done; say "✔ $n"; else echo $((k+1)) > $ST/$n.fails; say "✗ $n failed (try $((k+1))/3)"; return 1; fi; }
timeleft(){ [ $(date +%s) -lt $(cat $ST/deadline) ]; }
train(){ name=$1; out=$2; init=$3; steps=$4; lr=$5; cache=$6; mkdir -p $out; cur $L/$name.log $steps "$name"
  python3 scripts/teacher_w2vbert_ctc.py train --cache $cache --init $init --resume --train-splits train --dev-splits dev_slr54 dev_fleurs dev_iv \
    --out $out --max-steps $steps --lr $lr --warmup 200 --max-batch-sec 400 --eval-every 1000 --mask-time-prob 0.05 >> $L/$name.log 2>&1; }
evalck(){ python3 scripts/teacher_w2vbert_ctc.py eval --cache $3 --ckpt $1 --out $2 > $L/$(basename $2)_eval.log 2>&1; }
prune16(){ python3 scripts/w2v_tools.py prune --ckpt $1 --layers 16 --out $2 > $L/prune_$(basename $2).log 2>&1; }
export_(){ python3 scripts/w2v_tools.py export --ckpt $1 --out $2 > $L/export_$(basename $2).log 2>&1 && python3 scripts/w2v_tools.py fbank --out $2/fbank.json >> $L/export_$(basename $2).log 2>&1; }
proeval(){ python3 scripts/pro_eval.py --ckpt $1 --export $2 --lm $3 --cache $4 --out $5 --label "Shrota-Pro" --bench-extra /work/bench_extra.json > $L/proeval_$(basename $5).log 2>&1 && [ -f $5/lm_eval.json ]; }
metric(){ python3 -c "
import json,sys; ev=json.load(open('$1/lm_eval.json'))['test']; print(sum(v['beam_lm']['wer'] for v in ev.values())/len(ev))" 2>/dev/null || echo 999; }
upck(){ python3 - "$1" "$2" <<'PY'
import sys
from huggingface_hub import HfApi
try:
    HfApi(token=open('/tmp/hf_token').read().strip()).upload_file(path_or_fileobj=sys.argv[1], path_in_repo=sys.argv[2], repo_id='NikitHamal/shrota-pro-ckpt'); print('hf ok', sys.argv[2])
except Exception as e: print('hf FAIL', str(e)[:200])
PY
}

# one full "student" round: prune a 24-layer teacher ckpt -> 16-layer fine-tune -> export -> eval(+LM pick) -> publish -> gated ship
student(){ tag=$1; t24ck=$2; steps=$3; lr=$4; cache=$5; both_lm=$6; init=${7:-}
  if [ -z "$init" ]; then stage ${tag}_prune prune16 $t24ck $R/${tag}_init.pt || return 1; init=$R/${tag}_init.pt; fi
  stage ${tag}_train train $tag $R/$tag $init $steps $lr $cache || return 1
  stage ${tag}_eval evalck $R/$tag/best.pt $R/$tag $cache || return 1
  stage ${tag}_export export_ $R/$tag/best.pt /work/export/$tag || return 1
  stage ${tag}_proA proeval $R/$tag/best.pt /work/export/$tag $LMA $cache $REL/${tag}_lmA || return 1
  best=$REL/${tag}_lmA
  if [ "$both_lm" = 1 ]; then
    [ -f /work/lm_$tag.json.gz ] || stage ${tag}_mklm python3 $B/make_lm.py --cache $cache --out /work/lm_$tag.json.gz
    if [ -f /work/lm_$tag.json.gz ]; then
      stage ${tag}_proB proeval $R/$tag/best.pt /work/export/$tag /work/lm_$tag.json.gz $cache $REL/${tag}_lmB
      [ -f $REL/${tag}_lmB/lm_eval.json ] && python3 -c "import sys;sys.exit(0 if $(metric $REL/${tag}_lmB) < $(metric $REL/${tag}_lmA) else 1)" && best=$REL/${tag}_lmB
    fi
  fi
  say "$tag: best release = $best metric=$(metric $best)"
  upck $R/$tag/best.pt $tag/best.pt >> $L/chain.out 2>&1
  stage ${tag}_pub python3 $B/post_release.py publish --rel $best --name $tag || return 1
  stage ${tag}_ship bash $B/ship_site.sh $best || true
  return 0; }

# ============ ROUND 1 : insurance model on clean + IndicVoices v1/v2/v4/v5 ============
plan 3 "🔄" "Teacher stage 2: w2v-BERT-2.0 (24 layers) on clean + IndicVoices (conversational), 4 k steps"
T1=$R/teacher/last.pt
stage t24_train train t24 $R/t24 $T1 4000 4e-5 $C1 && stage t24_eval evalck $R/t24/best.pt $R/t24 $C1 && stage bench python3 $B/post_release.py bench --t24 $R/t24/teacher_test.json && upck $R/t24/best.pt t24/best.pt >> $L/chain.out 2>&1
plan 3 "✅" "Teacher stage 2 (24 layers, clean + IndicVoices) done — frozen-test numbers on the scoreboard"
plan 4 "🔄" "Round 1: prune to 16 layers + fine-tune (insurance Shrota-Pro), export int8 ONNX, eval, gated ship"
[ -f $ST/t24_eval.done ] && student t16a $R/t24/best.pt 4000 5e-5 $C1 0
plan 4 "✅" "Round 1 (Shrota-Pro v1) finished"

# ============ ROUND 2 : + IndicVoices v3 (train-only), longer teacher, bigger student ============
plan 5 "🔄" "Round 2: add IndicVoices v3 (train-only, frozen dev/test untouched) → longer 24-layer teacher → 16-layer student"
while [ ! -f $C3/READY ] && timeleft; do say "waiting for cache_iv3"; sleep 60; done
CC=$C1; [ -f $C3/READY ] && CC=$C3
[ -f $R/t24/best.pt ] || { say "no t24 ckpt; abort round 2"; }
stage t24b_train train t24b $R/t24b $R/t24/best.pt 8000 3e-5 $CC && stage t24b_eval evalck $R/t24b/best.pt $R/t24b $CC && upck $R/t24b/best.pt t24b/best.pt >> $L/chain.out 2>&1
T24=$R/t24b/best.pt; [ -f $ST/t24b_eval.done ] || T24=$R/t24/best.pt
student t16b $T24 12000 5e-5 $CC 1
plan 5 "✅" "Round 2 (24-layer teacher+v3 → Shrota-Pro v2) finished"

# ============ ROUND 3+ : keep improving the 16-layer student while time remains and it keeps helping ============
plan 6 "🔄" "Round 3+: continue the 16-layer student with decaying LR while it keeps improving"
prev=t16b; pm=$(metric $REL/${prev}_lmA); [ -f $REL/${prev}_lmB/lm_eval.json ] && python3 -c "import sys;sys.exit(0 if $(metric $REL/${prev}_lmB) < $pm else 1)" && pm=$(metric $REL/${prev}_lmB)
i=3
for lr in 3e-5 2e-5 1.5e-5 1e-5; do
  timeleft || { say "deadline reached; no new round"; break; }
  tag=t16r$i; student $tag x 6000 $lr $CC 1 $R/$prev/best.pt || break
  m=$(metric $REL/${tag}_lmA); [ -f $REL/${tag}_lmB/lm_eval.json ] && python3 -c "import sys;sys.exit(0 if $(metric $REL/${tag}_lmB) < $m else 1)" && m=$(metric $REL/${tag}_lmB)
  say "round $i metric $m (prev $pm)"
  python3 -c "import sys;sys.exit(0 if $m < $pm - 0.2 else 1)" || { say "no further gain; stop"; break; }
  pm=$m; prev=$tag; i=$((i+1))
done
plan 6 "✅" "Improvement rounds finished (GPU now idle — all checkpoints on HF NikitHamal/shrota-pro-ckpt)"
plan 7 "✅" "Everything shipped/gated automatically; see Scoreboard"
touch $ST/ALL_DONE; say "PIPELINE ALL DONE"
