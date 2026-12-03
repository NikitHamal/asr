# GPU sprint status (snapshot, 2026-12-02) — honest numbers only

Box: NVIDIA RTX PRO 6000 Blackwell (97 GB, shared by all jobs below), 20 CPU / 160 GB RAM. All checkpoints sync to the **public** HF repo
`NikitHamal/shrota-v3` (rolling top-K stays on the box). Nothing here touches Sakhiya/TTS. No secrets are stored in the repo.

## Data / leakage
* 146,328 train clips (105.6 h), speaker- **and** sentence-disjoint dev/test. `data_audit.json`: **all 5 leak gates = 0**; `gpu_launch.sh` re-checks them
  before every launch (verified again before the KD run).
* Pseudo-labelled / private mined audio is **not** used anywhere yet (owner rule: only after the clean baseline is beaten, training-only, never in dev/test).

## Fair frozen-test benchmark (greedy unless noted; same normaliser + metric for every system)
| system | test_slr54 WER/CER | test_fleurs WER/CER | test_cv17 WER/CER |
|---|---|---|---|
| whisper-small (forced `ne`, loop-guarded) | 150.5 / 79.0 | 121.2 / 59.1 | 113.9 / 58.2 |
| whisper-large-v3 (forced `ne`, loop-guarded) | 98.0 / 46.7 | 89.8 / 25.3 | 81.4 / 27.4 |
| MMS-1b-all (`npi`) | 73.2 / 40.1 | **31.3 / 8.5** | **52.8 / 16.4** |
| **Shrota-base** (18.8 M, step 13.4 k of 45 k, *stopped early to free GPU*) | **40.4 / 24.8** | 44.0 / 17.1 | 53.8 / 18.2 |
| Shrota-base + 3-gram LM beam (dev-tuned α/β) | **38.2 / 23.6** | 40.7 / 16.3 | 47.2 / 16.5 |

Reading: the old "244 % Whisper" number was a no-language-forcing / hallucination artefact; with forced Nepali and a repetition guard Whisper is still
unusable on Nepali (98–150 %). **MMS-1b-all is the real competitor and it is still better than Shrota on out-of-domain FLEURS/CV17** — Shrota is only
ahead on in-domain SLR54 read speech. We do not claim otherwise. SLR54 labels are noisy (the w2v-BERT teacher itself only gets 37.7 % dev WER there).

Teacher (w2v-BERT 2.0 CTC, 580 M, still training, step 6000/12000): dev WER FLEURS **28.7** / SLR54 37.7 (CER 9.6 / 23.7) — the ceiling we distil toward.

## ONNX (base, `final_eval_export.py`)
18.8 M params · FP32 75.5 MB · INT8 **21.6 MB** · FP32 PyTorch↔ONNX max|Δ| **9.5e-6** (≤ 1e-5 ✔) · INT8 argmax agreement 100 % · no `ConvInteger` ·
INT8 RTF **0.004** (1 CPU thread) · offline vs 320 ms streaming on frozen tests: 40.4 → 45.5 (SLR54), 44.0 → 49.1 (FLEURS), 53.8 → 55.9 (CV17) WER.
Tiny (5 M) export is chained to run automatically when its training exits (`/work/finalize_chain.sh` → `final_tiny.log`).

## Runs in flight
| run | what | state |
|---|---|---|
| `tiny` (control, no KD) | 5 M, 40 k-step cosine | step ≈ 26 k, dev WER 45.0 (still improving) |
| `tiny_kd` | same arch + teacher distillation (hidden cosine + T=2 soft-logit KL, training-only heads) | running, 60 k-step schedule |
| `teacher` | w2v-BERT-2.0 char-CTC | step ≈ 6 k / 12 k; frozen-test eval chained on exit |
| TransliterationLM `cl04` (`--extra_w 0.4`) | clean-mix sweep | queued behind GPU memory (two OOMs while the GPU was full) |

Fixes made this session: dashboard card exceptions (stale module) · MMS+Whisper columns with per-clip WER in the playable-sample card · **KD loss
vectorised** (per-utterance python/GPU loop → batched gather; exact-equivalence test; ~8× faster steps, 98 s → 12 s per 50 steps) · casual romanizer
`फ→f` (`afno`) · zombie-aware job waiters (PID 1 never reaps, `kill -0` on a zombie lies).

## Dual-script output (Phase 3) — done and tested
`shrota3.infer.ShrotaASR(script="devanagari"|"romanized"|"both", style="standard"|"casual")`, offline and 320 ms streaming, rule engine ≈ 1 µs/char,
per-word streaming-safe. 22 dedicated tests (schwa deletion, halanta/conjuncts, nasalisation, numerals, danda, English loanwords/code-switch). Whole suite: 41+ pass.

## Not done yet / open (do not read as claimed)
* KD vs no-KD verdict (needs tiny_kd dev curve at matched steps — the schedules differ, 60 k vs 40 k, so compare at equal step only).
* Base-with-KD tier, CTC beam+LM on the tiny tier, INT8 WER/CER-vs-FP32 equality on frozen tests.
* Training-only pseudo-label ablation — gated on beating the clean baseline.
* No Next.js app exists in either repo (checked) — the "keep Next.js passing" item is vacuous; the Vite site in the sandbox root builds.

## Update — session pickup (GPU box was NOT fresh)
* The MoLab box was the same live box as above (RTX PRO 6000, GPU 100 % busy, teacher + `tiny_kd` + keepalive + samples loop running). Nothing was
  killed or relaunched; `gpu_launch.sh base` was deliberately **not** re-run (would collide with the running jobs on a full GPU; base was stopped at 13.4 k on purpose).
* `tiny` (no KD) finished 40 k steps: dev SLR54 WER/CER 43.3/27.0, FLEURS 46.1/19.4 (offline); 320 ms stream SLR54 45.4/24.8.
* KD vs no-KD at equal steps (dev, offline, SLR54 / FLEURS WER): 12 k → 46.9 / 52.5 (KD) vs 47.5 / 53.8 (no KD). Gap ≈ 0.6–1.3 pts, **within noise, not a verdict**;
  schedules differ (60 k vs 40 k), final comparison only at completion.
* Teacher ≈ step 9.5 k / 12 k; `tiny_kd` ≈ step 16.6 k / 60 k.
* Fixed `scripts/deploy_cards_gpu.py` (`-f` → `--code-file` + `--session` for marimo 0.25). All 8 live cards redeployed; the samples card shows 12 playable frozen-test
  clips with Ground truth | Shrota Devanagari | Shrota Romanized | MMS | Whisper.
* Remote test suite (CPU): 44 passed.
