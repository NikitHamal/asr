# GPU sprint 3 — pickup status (2026-12-02, honest numbers only)

Box: the same live MoLab RTX PRO 6000 Blackwell as sprint 2 (20 cores, 160 GB RAM, 97.9 GB VRAM, GPU time-shared by `base_kd` + 4–6 TLM jobs).
No new box was provisioned; the 146,328-clip / 105.6 h cache was already present and `data_audit.json` still reports **all 5 leak checks = 0**.
Nothing of Sakhiya/TTS touched. No tokens in git (only `/tmp` on the dev and GPU boxes). No pseudo-labelled audio used anywhere.

## What was verified this session
* `pytest tests` in `Shrota` on the GPU box: **44 passed** (dual-script, KD, normaliser/tokenizer, streaming/ONNX parity). `TransliterationLM` `pytest tests`: **26 passed**.
* Whisper baseline: already fixed in sprint 1/2 (language forced, shared normaliser, repetition guard). Frozen-test WER: whisper-small 150.5 / 121.2 / 113.9,
  whisper-large-v3 98.0 / 89.8 / 81.4 (SLR54 / FLEURS / CV17); the old unguarded 244 % is kept only in the `wer_unguarded` column. MMS-1b-all 73.2 / 31.3 / 52.8.
  Whisper does not meaningfully support Nepali, so these are plausible, not a harness bug.
* `base_kd` (18.8 M + w2v-BERT-2.0 KD) is **healthy**: dev WER 94.7 (step 1.2 k) → 74.6 (3 k) → 52.2 (6 k); step 6.9 k at ~1.4 steps/s while sharing the GPU
  (ETA to 36 k ≈ 5–6 h). Loss spikes (CTC 2.6 ↔ 4.9) are SortaGrad length-chunk effects, `gnorm` ≈ 1.5. Auto-finalizer `scripts/finalize_kd.sh base_kd` is armed
  (frozen eval + ONNX + HF push + LM tune). **No test-set number for `base_kd` yet — do not quote one.**
* TransliterationLM seed study (3 seeds × {control, clean mix w=0.3}): human_ne top-1 **0.5364 ± 0.0008 vs 0.5374 ± 0.0042**, unseen_ne top-1 0.7077 vs 0.7053.
  The 431k clean Romanized mix does **not** measurably help the 1.9 M model; production weights unchanged (see `TransliterationLM/plan/SWEEP_RESULTS_V4.md`).
  d192/enc4 control vs w∈{0.2,0.3} is still running (epoch ~12/40 at the time of writing).

## Dashboard (MoLab) changes
* Samples card is now **paged and filterable** (split dropdown, page slider, reload button), 30 unseen frozen-test clips (10/split) with playable audio and columns
  `Ground truth | Shrota Devanagari | Shrota Romanized (standard / casual) | MMS-1b | Whisper-small`, per-clip WER chips, and the mean per-clip WER over the filtered pool.
  The cell no longer depends on the 10 s refresh, so audio players are not torn down mid-playback (only the visible page embeds audio, ~2 MB).
* `scripts/deploy_cards_gpu.py` now runs each cell after create/edit and tracks ids returned by `create_cell` (cells created in a context are not in `ctx.cells` until exit).
  All 9 card cells report `BAD: 0`.
* The samples loop currently uses the **tiny_kd** best EMA checkpoint (`RUN=tiny_kd`); switch to `base_kd` once it has a checkpoint better than tiny_kd.

## Open / not claimed
* **`TransliterationLM/web/test_node.mjs` fails (0/118 identical) against the current `artifacts/`**, with both `onnxruntime-node` 1.31.1 and pinned 1.20.1 and with the
  WASM `onnxruntime-web` fallback — the JS decoder emits a repeated first character. That script and `eval/parity_cases.json` have not changed since the first commit,
  so it is most likely a stale legacy (CP3) test no longer matching the shipped `artifacts/` layout; the sprint-14 "88/88" parity used `scripts/js_parity_neural.js` with a
  Python-generated `expected.json` (not regenerated this session). Needs: regenerate expected.json, rerun `js_parity_*`, then delete or fix `test_node.mjs`.
  Note `web/` is plain JS — there is no Next.js app in either repo.
* No frozen-test result yet for `base_kd`, no multi-seed ASR KD verdict, no LM-fusion verdict, INT8 frozen-test WER equality not measured, streaming-vs-offline gap (~5 WER) not reduced.
* tiny FP32 ONNX raw log-prob parity 3.2e-5 (strict ≤1e-5 gate not met; probability-space 3.6e-7).
* Training-only pseudo-label ablation stays gated until the clean corpus beats MMS-1b on FLEURS/CV17. A `small` (15–30 M) tier has not been started — `base_kd` is the larger tier.
* Honest standing: ahead of MMS-1b only in-domain (SLR54); still behind on FLEURS (43.3 vs 31.3 WER) and tied on CV17. More *clean* data is the lever, not more steps.
