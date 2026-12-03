#!/bin/bash
cd /work/Shrota; export HF_HOME=/work/hf_cache PYTHONPATH=/work/Shrota:/work/Shrota/scripts GPU_FBANK=1
python3 scripts/prune_teacher.py --ckpt /work/runs/teacher/best.pt --out /work/runs/teacher16_init.pt --layers 16 > /work/logs/prune16.log 2>&1
mkdir -p /work/runs/t16_iv
python3 scripts/teacher_w2vbert_ctc.py train --cache /work/shrota3/cache_iv --init /work/runs/teacher16_init.pt --train-splits train --dev-splits dev_slr54 dev_fleurs dev_iv --eval-splits test_slr54 test_fleurs test_cv17 test_iv --out /work/runs/t16_iv --max-steps 5000 --lr 5e-5 --warmup 200 --max-batch-sec 400 --eval-every 1000 --mask-time-prob 0.05 > /work/logs/t16_iv.log 2>&1
