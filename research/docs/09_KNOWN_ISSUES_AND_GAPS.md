# 09 · Known issues, discrepancies, unverified claims, missing pieces

## Discrepancies inside the source material (resolve in favour of this list)
| where | problem | truth |
|---|---|---|
| `docs/SHROTA_README_ORIGINAL_v2_STALE.md` (original `Shrota/README.md`) | v2 tables (31.86 % SLR54 etc.), "outperforms Whisper/MMS" and 159,067 clips / 122.3 h description | Retracted: non-sentence-disjoint splits + pseudo-gold; see `02_…`, `plan/POSTMORTEM.md`. The README banner already says so; the body was never rewritten. |
| README "RTX PRO 6000" v2 training, "Zero-unsupported-op ONNX" | fine for v2 | v3 uses the same export rules, plus a different tokenizer/model. |
| `reports/frozen_test_summary.md` says "146,328 clips" vs `data_audit.json` 146,478 | cache vs. manifest counting (after decode drops) | use 146,478 / 105.63 h as the audited split size; the 150-clip difference is unexplained in the repo. |
| base_kd greedy test numbers differ slightly (37.17 vs 37.01 SLR54) | two eval passes (step-36 k harness vs web-release build) | both are in `evidence/`; quote the web-build row for the shipped model. |
| `plan/SPRINT_STATUS_6.md` says `export_w2v_onnx.py`, `pro_release.py`, `prune_teacher.py` were lost | Sprint 7 added `scripts/w2v_tools.py` (prune/export/fbank) and `scripts/pro_eval.py` instead | Only smoke-tested (`evidence/logs/proeval_smoke.log`, `test_export.log`); never run end-to-end on a trained 16-layer student. |
| Sprint 5 mentions `.github/workflows/pages.yml`, `npm test`, `tests/test_romanize.mjs` in `asr` | none exist in the current public `asr` repo (32 tracked files: site, model, samples, vendor) | consider re-adding. |
| Sprint 5: "private `asr` site" | `asr` is **public** now | owner changed visibility; README of `asr` is 4 lines. |

## Claims that are NOT verified (do not repeat as facts)
* INT8 frozen-test WER vs fp32 (only argmax-agreement probe: 100 %; max |Δ| log-prob 0.98 base / 1.8 tiny).
* Real-browser performance of the site (only node + ORT-WASM verification; no headless browser available in the sandbox).
* Android Kotlin engines (Shrota v2 and TLM) have never been compiled or run.
* `scripts/box/bootstrap_fresh.sh`, `supervisor.sh` on a fresh GPU box ("syntax-checked only").
* Any statement about Ampixa/Namche or "best of Nepal".
* Streaming quality of v3 beyond PyTorch chunked eval (no streaming ONNX for v3).
* Romanized-output quality (no human reference measured).
* Unit-test pass counts ("15/15") were observed in earlier sprints, **not re-run for this pack** (this pack's author ran only the offline ONNX demo and generated the tables).

## Technical debt / risks
* `scripts/box/nb.py` is Marimo notebook-cell code (top-level `async with`) — not valid standalone Python (`compileall` flags it); every other file under `code/` byte-compiles.
* `scripts/box/*`, `scripts/molab_exec.py`, `scripts/sync_to_molab.sh`, `monitor/*` are tied to the dead MoLab/`/work` setup.
* No `requirements.txt`/lockfile; HF `transformers` API drift can break `teacher_w2vbert_ctc.py` (`evidence/logs/t24_eval.log` ends in `RuntimeError: Error(s) in loading state_dict for Wav2Vec2BertForCTC: Unexpected key(s): "wav2vec2_bert.masked_spec_embed"` — `eval` mode builds the HF model and strict-loads the saved state; the checkpoint contains a key the installed `transformers` version no longer has. Fix: `load_state_dict(..., strict=False)` after filtering that key, or pin the transformers version used for training. This means the t24 stage-2 frozen **test** evaluation never completed — only its dev numbers exist). The `proeval_smoke`/`test_export` logs are plumbing smokes on n=4 clips of an untrained export (WER 100 %), not results.
* The pruned LM (29 MB gz, 813 k words) is larger than the acoustic int8 model (21.6 MB); download size matters for mobile/browser.
* FLEURS test has 343 unique sentences (726 clips); CV17 test n=283 → wide CIs; no bootstrap CIs are reported anywhere. Adding bootstrap CIs to `eval_v3.py` is cheap.
* HF repos hold fp16 checkpoints that can't be diffed against ONNX exports without the GPU box code path; the `web/base_kd/model.int8.onnx` in HF is byte-identical in size (21,573,046 B) with the `asr` repo copy; SHA-256 in `08_RELEASE_ASSETS.md`.

## Lost forever (rebuild required)
Waveform caches `cache`, `cache_iv`, `cache_iv3`; raw IndicVoices v1–v5 archives (~100+ GB); the `/work/runs/*` local state of boxes beyond what was synced to HF; any box-only scripts not committed.
