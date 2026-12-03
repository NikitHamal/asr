# Sprint 4 — pickup status (2026-12-02, honest numbers only)

## What the box actually was
The "fresh GPU box" was **not fresh**: the same MoLab RTX PRO 6000 (97.9 GB, 20 cores) from sprints 2–3 was still alive with
`base_kd` training (PID 46121 + dataloader workers), TLM seed jobs, `/work/keepalive.sh` (heartbeat OK), `refresh_samples_loop.sh`, and the
146 k-clip cache (`data_audit.json`: all 5 leak checks = 0). Therefore **`gpu_launch.sh base` was deliberately NOT re-run** — it would have
started a second job fighting `base_kd` for the same GPU. Nothing was killed. No pseudo-labelled data was used. Sakhiya/TTS untouched.

## Verified this session
* `base_kd`: dev WER 94.7 (1.2 k) → 74.6 (3 k) → 52.2 (6 k) → **46.1 (9 k)**; step ~10.5 k, gnorm ≈ 0.8–0.9, CTC ≈ 1.0–1.4 (periodic 4.3 spikes = SortaGrad length chunks). Not stalled.
* tiny_kd dev WER has plateaued (41.9 over the last 6 k steps): more steps on the same 105 h will not help, more *clean* data / the bigger tier will.
* Test numbers: `reports/frozen_test_summary.md` (tiny, tiny_kd, early base snapshot).
* MoLab cards: 9 cells idle/clean, keepalive heartbeat advancing, `samples.json` has 30 unseen clips with playable WAV + `ref | Devanagari | Romanized (standard/casual) | MMS-1b | Whisper-small`.
  The samples loop still reads `tiny_kd`; switch to `base_kd` only after it beats tiny_kd on dev.

## Bug found (TransliterationLM, fixed)
`eval/s14/parity14.mjs` used `Object.keys()` on arrays, so the "sentences/words" it compared were `"0","1",…`: a large part of the earlier JS-vs-Python
parity was vacuous. Fixed; real result on the shipped `docs/` bundle: **345/347 sentences identical, 806/806 word top-3 lists identical**; the 2 diffs
(`५ बाजेको` vs `५ बजेको`) are the documented ORT-Python vs ORT-Node float near-ties. The stale CP3 `web/test_node.mjs` was replaced by a gate against
`eval/parity_expected_py.json` (`scripts/make_parity_expected.py`), tolerance 1 %. Note `web/` and `docs/` are plain JS; there is no Next.js app in either repo.

## Still open (not claimed)
* base_kd frozen test + ONNX + HF push (auto-finalizer `scripts/finalize_kd.sh base_kd` is armed; ETA ≈ 5 h at ~1.4 steps/s while the GPU is shared).
* FP32 ONNX raw log-prob parity 3.4e-5 (> 1e-5 gate; prob-space 3.6e-7); INT8 frozen-test WER equality; streaming-vs-offline gap (~5 WER).
* LM shallow-fusion verdict; `small` 15–30 M tier; any pseudo-label ablation (gated until the clean corpus beats MMS-1b on FLEURS/CV17).
* Local dev sandbox has no GPU/torch/pytest; the 44-test Shrota and 26-test TLM suites were last run on the GPU box (sprint 3) and were **not** re-run here.
