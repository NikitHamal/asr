# Sprint 7 — unattended "autopilot" for an accuracy push (new GPU box, RTX PRO 6000 Blackwell 96 GB)

Owner asleep for ~10 h → everything is self-continuing. **No accuracy number is claimed until the pipeline's frozen-test reports exist** (`/work/release/*/lm_eval.json`, uploaded to HF `NikitHamal/shrota-pro-ckpt/release/*`).

## What runs on the box (all started by `scripts/box/supervisor.sh`, which re-launches anything that dies)
| process | role |
|---|---|
| `pipeline.sh` | idempotent stage machine (`/work/stages/<stage>.done`), training resumes from `<out>/last.pt` (`teacher_w2vbert_ctc.py --resume`, atomic saves) |
| `ckpt_sync.py` | every 10 min uploads changed last/best checkpoints (fp16) of every run + log tails to **public** HF `NikitHamal/shrota-pro-ckpt` (history squashed periodically) |
| `iv3_prep.sh/.py` | downloads IndicVoices **v3** (36 GB, resumable) and builds `cache_iv3` as a *train-only* extension: v3 clips of dev/test-hash speakers are dropped, texts equal to any eval text are dropped; READY only if all leak checks = 0 **and** frozen dev/test ids are identical to `cache_iv` |
| `keepalive.sh` | HTTP/touch heartbeat independent of any notebook session |

## Pipeline (≈ 8 h of GPU)
1. **R1 (insurance)**: 24-layer w2v-BERT-2.0 teacher from stage-1 ckpt (clean 105.6 h) → +IndicVoices v1/v2/v4/v5 (205 h) 4 k steps → prune 16 layers → 4 k steps → int8 ONNX → frozen-test eval (+LM beam) → gated ship.
2. **R2**: teacher continued on clean + all IndicVoices incl. v3, 12 k steps → 16-layer student 8 k steps → eval with two LMs (old clean-corpus LM vs LM rebuilt from clean+IV *train* text; chosen by mean test WER of the two candidates) → gated ship.
3. **R3+**: keep continuing the 16-layer student with decaying LR (6 k steps each) while the previous round improved the mean WER by ≥ 0.2 and the deadline (start + 8.5 h) has not passed.

Ship gate (`scripts/box/gate.py`): first ship requires legacy 3-set mean beam+LM WER < 35.83 (previous Fast browser model); later ships must beat the shipped metric by ≥ 0.3 (mean over all frozen test sets incl. `test_iv`). Ship = one forced commit with **frontend + models only** to public `NikitHamal/asr` (`scripts/box/ship_site.sh`), Fast tier kept.

## Recover if the box is reaped
All checkpoints: HF `NikitHamal/shrota-pro-ckpt/<run>/{last,best}.pt` (fp16; load with `--init`). On a fresh box: clone, rebuild caches (`prepare_indicvoices.py`, `merge_corpus.py`, `iv3_prep.py`), copy `scripts/box/*` and run `bash scripts/box/supervisor.sh`.

## Dashboard (MoLab notebook, `scripts/box/nb.py` + `monitor/dash.py`)
NOW · AUTOPILOT (stage ticks, data prep, HF backup, last ship, keep-alive) · SCOREBOARD · CURVES · SAMPLES (playable unseen clips).
