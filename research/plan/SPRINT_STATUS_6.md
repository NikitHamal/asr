# Sprint 6 — Shrota-Pro (w2v-BERT student) attempt: honest status

**Outcome: no new model was shipped; the public site (`NikitHamal/asr`) is unchanged (Shrota-Base + 3-gram beam).
No accuracy breakthrough is claimed.** The MoLab GPU box was terminated by the platform (HTTP 410 "Gone") while the 16-layer run
was at ~1.7 k / 5 k steps; all box-local checkpoints/logs were lost (nothing had been uploaded to HF yet — next run must upload `last.pt` every 1 k steps).

## What was learned (real numbers)
* **Training bottleneck found & fixed:** the HF `SeamlessM4TFeatureExtractor` ran on CPU (1.34 s per 64×8 s clips, GPU ≈ idle).
  `shrota3/w2v_fbank.py` re-implements it batched on GPU (24 ms, max|Δ| ≤ 5e-3 on near-floor bins vs HF) → 82 → 190 steps/min for the 8-layer student.
* **8-layer student (every-3rd-layer prune of the fine-tuned teacher), 312 h = clean 105.6 h + IndicVoices 206.9 h:**
  dev WER (slr54 / fleurs / iv) 68.6/71.9/63.6 @1.5 k → 58/58/53 @3 k → 49.1/52.6/45.4 @ (3 k + 3 k, SpecAugment 0.05). Plateauing far above Shrota-Base (≈37 greedy on test sets):
  an 8-of-24 layer prune is too aggressive for this budget. Decision: 16-layer student (init layers 0,2,3,5,6,8,9,11,12,14,15,17,18,20,21,23; ~107 steps/min, 5 k steps ≈ 47 min) — interrupted by the box loss.
* ONNX path for the browser (`export_w2v_onnx.py` / `pro_release.py` — **these two scripts only existed on the lost box and were never committed; they must be re-written**: conv→Linear surgery, int8 MatMulInteger, no ConvInteger) verified: fp32 parity 2e-5, 8-layer int8 222 MB, 1-thread native RTF 0.09 (10 s audio in 0.92 s).
* JS front-end (`web_frontend_pro/js/fbank_w2v.js`) reproduces the HF features (max|Δ| 3.5e-4 / 2.2e-5 on two unseen clips, 42 ms for 8 s) — `fbank_parity_test.mjs`.

## Standing (unchanged, frozen test sets, WER / CER %)
See `SPRINT_STATUS_5.md`. The 24-layer teacher (FLEURS 25.1) remains the only system clearly ahead of Base on read speech; it is not browser-sized (fp32 ONNX > 2 GB protobuf limit, int8 ≈ 600 MB).
Ampixa/Namche: no public model/API available to us, so no comparison is claimed.

## Ready to resume on a new GPU box
1. `python scripts/prune_teacher.py --ckpt runs/teacher/best.pt --layers 16` → `scripts/box/launch16.sh` (GPU fbank is automatic) → `scripts/box/chain16.sh` (eval → export → LM → samples → scoreboard → HF upload; it calls the two lost scripts above, so re-create them first).
2. `scripts/box/ship_site.sh`: builds frontend + models only (model split in 90 MB parts, Fast tier = existing 21 MB model, default tier chosen by a mean-WER gate) and force-pushes **one** commit to the public `asr` repo. Frontend sources: `web_frontend_pro/` (tier switch, parts downloader, benchmark table, w2v front-end).
3. Dashboard: `monitor/dash.py` + `scripts/box/nb.py` (4 clean sections: NOW · SCOREBOARD · CURVES · SAMPLES with audio).
