# GPU sprint 2 — pickup status (2026-12-02, honest numbers only)

Box: same live MoLab RTX PRO 6000 Blackwell (not fresh; 146,328-clip / 105.6 h cache already present). `data_audit.json` re-read: **all 5 leak checks = 0**
(speaker overlap train↔dev/test SLR54, text overlap train↔{test FLEURS, test SLR54, dev SLR54, test CV17}). No pseudo-labelled/private audio used anywhere.
Nothing of Sakhiya/TTS touched. No secrets in git (tokens only in `/tmp` on the dev + GPU boxes). Checkpoints sync to the **public** HF repo `NikitHamal/shrota-v3`.

## Finished this session: `tiny_kd` (5.1 M, w2v-BERT-2.0 distillation, 60 k steps)
| frozen test (greedy, same normaliser) | tiny (no KD, best@34k) WER/CER | **tiny_kd** (best@57k) WER/CER | tiny_kd 320 ms stream WER/CER |
|---|---|---|---|
| test_slr54 | 41.4 / 25.3 | **40.0 / 24.4** | 45.4 / 26.6 |
| test_fleurs | 46.2 / 18.7 | **43.3 / 17.1** | 49.9 / 20.2 |
| test_cv17 | 56.6 / 19.7 | **53.3 / 17.6** | 56.2 / 20.1 |

Distillation gives a consistent, same-architecture gain of **−1.4 / −2.9 / −3.4 WER** (SLR54 / FLEURS / CV17), measured on frozen tests, single seed
(no variance estimate yet — treat the SLR54 delta as suggestive, FLEURS/CV17 as clearer). The 5.1 M student now matches the 13.4 k-step 18.8 M `base`
checkpoint on these tests. It is still **behind MMS-1b-all on FLEURS (31.3) and CV17 (52.8 WER ≈ tie)**; we are ahead only on in-domain SLR54.
Train CTC loss (≈0.7) vs dev WER (≈40) shows a generalisation gap: the corpus is small and SLR54 has only 54.7 % unique sentences. More *clean* data, not more
steps, is the lever — pseudo-labelled audio stays gated (see below).

ONNX (tiny_kd, `shrota3.export`): 5.1 M params · FP32 20.6 MB · **INT8 6.61 MB** · no `ConvInteger` · INT8 RTF **0.0025** (1 CPU thread) ·
argmax agreement FP32/INT8 100 %. FP32 parity vs PyTorch on a *pure-noise* 6 s input: probability-space max|Δ| **3.6e-7**; raw log-prob max|Δ| **3.2e-5**
(1.6e-5 over log-probs > −15) — i.e. the strict "≤ 1e-5 on raw log-probs" gate is **not met for tiny** (it was for base: 9.5e-6); the discrepancy is float32
noise in the deep negative tail (p < 3e-7) that never affects decoding. `export.py` now records all three numbers. INT8 WER on frozen tests not measured yet.

## In flight (all detached, resumable, auto-finalizing)
| job | state |
|---|---|
| `base_kd` (18.8 M + KD, 36 k steps) | restarted from its step-1.2 k checkpoint after being paused so `tiny_kd` could finish alone (GPU time-slicing gave the flagship 1/5 of the GPU). Broke out of all-blank CTC phase by step ~1.2 k (CTC 5.3 → 2.5; the no-KD base run needed longer). `scripts/finalize_kd.sh base_kd` will run frozen eval + ONNX + HF push + dev-tuned LM beam when it exits. |
| `tiny_kd` LM tuning | CTC prefix-beam + 3-gram (dev-only α/β) running (`/work/runs/lm_tune_tiny_kd.json`) — verdict pending; LM is 230 MB so it is a desktop-tier option only, never the edge model. |
| TransliterationLM seed study | `scripts/tlm_seed_study.sh`: 2 extra seeds × {control, clean-mix w=0.3} for the 1.9 M model, then d192/enc4 control vs w∈{0.2,0.3}; frozen while `tiny_kd` finished, resumed by `scripts/orchestrate_after_tiny.sh`. Picks use only decontaminated held-out sets. |

## Process bugs found and fixed
* A finalizer waiter started before `base_kd` had re-launched and ran on a step-1.2 k checkpoint; killed by exact PID, bogus artifacts deleted, nothing pushed to
  `shrota_test.json`; `finalize_kd.sh` now waits for the run to appear first.
* Dashboard samples loop was pinned to the stale 13 k `base` run → now `RUN=tiny_kd` (switch to `base_kd` once it has a good checkpoint).
* MoLab cards: deploy must run **detached** (`pair execute` deadlocks if launched from inside the same kernel); `scripts/deploy_cards_gpu.py` needs the
  `sess-…` id (not `s_…`) in `/tmp/molab_session`.

## Still open (do not read as claimed)
* `base_kd` result, KD verdict with multiple seeds, LM-fusion verdict, INT8 frozen-test WER/CER equality, tiny/base streaming-vs-offline gap (~5 WER) reduction.
* Training-only pseudo-label ablation: gated on beating MMS-1b on FLEURS/CV17 with the clean corpus; not started.
* TransliterationLM: earlier sweep was within ±0.5 pt noise; production weights unchanged until the seed study says otherwise.
