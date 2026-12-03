#!/bin/bash
# after the Pro run finishes: frozen eval -> ONNX int8 -> LM tune/eval -> samples -> scoreboard -> HF upload.  Logs: /work/logs/chain_pro.log
cd /work/Shrota; export HF_HOME=/work/hf_cache PYTHONPATH=/work/Shrota:/work/Shrota/scripts GPU_FBANK=1
while ! grep -q "teacher done" /work/logs/t16_iv.log; do sleep 20; done
echo "$(date +%T) training done"
R=/work/runs/t16_iv
python3 scripts/teacher_w2vbert_ctc.py eval --cache /work/shrota3/cache_iv --ckpt $R/best.pt --out $R > /work/logs/pro_eval.log 2>&1; echo "$(date +%T) eval done"
python3 scripts/export_w2v_onnx.py --ckpt $R/best.pt --out /work/export/pro > /work/logs/pro_export.log 2>&1; echo "$(date +%T) export done"
python3 scripts/dump_w2v_fbank.py --out /work/export/pro/fbank.json >> /work/logs/pro_export.log 2>&1
python3 scripts/pro_release.py --ckpt $R/best.pt --export /work/export/pro --lm /work/shrota3/cache/lm4.gz --cache /work/shrota3/cache_iv --out /work/release/pro --label "Shrota-Pro · 16-layer w2v-BERT · 312 h" > /work/logs/pro_release.log 2>&1; echo "$(date +%T) release done"
python3 scripts/make_samples_pro.py /work/release/pro /work/export/pro/chars.json > /work/logs/pro_samples.log 2>&1
python3 scripts/update_scoreboard.py > /work/logs/pro_score.log 2>&1
python3 - > /work/logs/pro_hf.log 2>&1 <<PY
from huggingface_hub import HfApi
t=open("/tmp/hf_token").read().strip(); a=HfApi(token=t)
a.create_repo("NikitHamal/shrota-v3", repo_type="model", private=False, exist_ok=True)
print(a.upload_folder(folder_path="/work/release/pro", repo_id="NikitHamal/shrota-v3", path_in_repo="web/pro_t16", commit_message="Shrota-Pro web release"))
PY
echo "$(date +%T) ALL DONE"; touch /work/release/pro/DONE
