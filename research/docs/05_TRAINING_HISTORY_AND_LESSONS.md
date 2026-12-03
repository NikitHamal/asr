# 05 · Training history & lessons (v1 → v3, sprints 1–8)

Full original write-ups: `../plan/POSTMORTEM.md`, `ARCHITECTURE_V3.md`, `SPRINT_STATUS*.md`, `GPU_RUNBOOK.md`, `../eval/v1_autopsy.md`. This is the condensed, evidence-ranked version.

## Timeline
| phase | what happened | outcome |
|---|---|---|
| v1 / v2 (2026-11) | 8×→4× causal FastConformer + TDT/CTC trained from scratch on ≈105–122 h SLR54-dominated data (RTX PRO 6000 Blackwell box). | Published WER/“beats Whisper & MMS” numbers later shown invalid (leakage, pseudo-gold, weak baselines). v1 autopsy: 57 % WER *on its own training set*. |
| audit (2026-12-02) | Full post-mortem; rebuilt leak-free data (speaker+sentence disjoint); new v3 code (`shrota3/`) with 15 unit tests; real-audio single-batch overfit → 0 % WER; ONNX INT8 export parity. | `plan/POSTMORTEM.md`. |
| sprint 3–4 | GPU training of tiny / tiny_kd / base / base_kd; w2v-BERT teacher. | Frozen-test table (`01_…`). KD ≈ −1.4/−2.9/−3.4 WER (tiny). |
| sprint 5 | Browser site (`asr`), pruned 3-gram LM (keeps ≈85 % of the full-LM gain: full 34.3/35.8/42.8 vs pruned 35.0/36.7/43.0), IndicVoices pipeline + partial-KD trainer. | Live model = base_kd + LM. |
| sprint 6 | GPU box terminated (HTTP 410) mid-run; found HF CPU fbank bottleneck → GPU fbank (82 → 190 steps/min). 8-layer w2v student plateaued (dev 49–53). | Nothing shipped; local ckpts lost. |
| sprint 7 | "Autopilot" (supervisor, resumable pipeline, 10-min public-HF checkpoint sync, IV v3 train-only extension, gated ship). Teacher stage 2 (`t24`: 312 h, 4 k steps) done, stage 3 (`t24b`, 445 h) at ≈ step 6650/8000. | Box lost again before the 16-layer student. |
| sprint 8 | Box #2 dead on arrival (410). Wrote `pdl.py`, `bootstrap_fresh.sh`; honest status. | No new numbers. |
| 2026-12-03 | Owner: MoLab box is dead — leave it; this documentation/hand-off pack created. | `research/` + GitHub release. |

## What worked (measured)
1. **Fixing evaluation** (speaker+sentence-disjoint, shared normaliser, strict+lenient) — made every later number meaningful.
2. **Dynamic-chunk, RoPE, LayerNorm Conformer-CTC** replacing fully-causal TDT+CTC: one model for offline (best) and 320 ms streaming.
3. **Knowledge distillation from w2v-BERT-2.0** (logits + hidden states): tiny 5.1 M −1.4/−2.9/−3.4 WER (SLR54/FLEURS/CV17); base_kd vs base: dev 42.7 → 38.9.
4. **Word 3-gram LM beam search**: −2.0 / −2.3 / −6.0 WER on SLR54 / FLEURS / CV17 over greedy (CV17 gains most: Common Voice sentences share vocabulary with news text).
5. **Real, diverse, human-verified speech** (IndicVoices): `iv_base` dev_fleurs 39.6 → 36.4 greedy, without hurting dev_slr54. The data, not the architecture, is the bottleneck.
6. GPU fbank for the w2v teacher (55× faster front-end → GPU-bound training).

## What did not work / was refuted
* Bigger edge models (base256_kd 39.97, wide_kd 39.76 dev vs base_kd 38.91): no gain at this data scale. Character-level base_kd: worse (43.5).
* The "8× subsampling frame starvation" hypothesis: refuted (4×: 7.28 frames/token mean, 0 % CTC-infeasible).
* 8-of-24-layer pruned teacher student (dev ≈ 49–53): too aggressive for the budget; 16-layer untested.
* Broken v1 TDT loss (detached encoder): 97.6 % WER; replaced by CTC + InterCTC.
* Private "mined conversational/Vedic gold" evaluation: invalid (see `02_…`).
* Operational: GPU boxes were reaped three times; anything not on public HF was lost. HF *private* quota was full → all checkpoints are now on **public** repos.

## Root-cause ranking of the original failures (from POSTMORTEM, abridged)
1) fully-causal encoders with no look-ahead (15–50 % relative WER loss in the literature); 2) under-training; 3) broken transducer loss; 4) evaluation traps (leakage, pseudo-gold, bad baselines);
5) augmentation bugs (per-batch SpecAugment masks); 6) capacity vs 105 h of one read-speech domain (SLR54 = 94 % of data); 7) hand-rolled tokenizer; 8) (refuted) subsampling rate; 9) Shuddha metric mismatch; 10) hosting/ops.

## Quantitative anchors for planning
* Edge student ceiling on 105 h clean data ≈ 37 greedy / 35 with LM on SLR54, 39 / 37 on FLEURS. Teacher on same data: 32 / 25.
* Throughput: runbook health target for base is ≥ 2,000 audio-h per wall-h on the training GPU (a target, not a recorded measurement); measured (sprint 6) 8-layer w2v student 82 → 190 steps/min with GPU fbank, 16-layer ≈ 107 steps/min; teacher stage 3 reached step ≈ 6,650 in ≈ 89 min of its resumed run (`evidence/logs/t24b.log`).
* Teacher stage 2 dev (n=400/305): SLR54 36.7 / FLEURS 27.1 (best mean 32.14) at 4 k steps; still improving slowly.
