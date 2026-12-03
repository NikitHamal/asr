# Sprint 5 — accuracy breakthrough attempt + private `asr` site (honest status)

## Where we really are (frozen test sets, strict WER / CER %, no test tuning)
| system | OpenSLR-54 | FLEURS | CV17 |
|---|---|---|---|
| **Shrota-Base (base_kd) + pruned-3-gram beam (browser build)** | 34.99 / 21.94 | 36.71 / 14.16 | 42.99 / 14.47 |
| Shrota-Base greedy | 37.01 / 22.87 | 38.99 / 14.80 | 48.94 / 16.08 |
| Shrota-Tiny-KD greedy (5.1 M, 6.6 MB) | 39.98 / 24.44 | 43.27 / 17.10 | 53.25 / 17.59 |
| w2v-BERT-2.0 teacher, 580 M, greedy (server only) | 32.25 / 19.72 | **25.05 / 7.60** | 36.67 / 8.58 |
| MMS-1b-all (zero-shot) | 73.23 / 40.08 | 31.29 / 8.53 | 52.75 / 16.42 |
| Whisper-large-v3 / small (zero-shot) | 98.0 / 150.5 | 89.8 / 121.2 | 81.4 / 113.9 |

**Not "best of Nepal" yet.** On FLEURS the 580 M teacher (25 WER) and even MMS-1b (31) beat every model small enough for a browser.
The pruned LM keeps ~85 % of the full-LM gain (full: 34.3 / 35.8 / 42.8) at 29 MB gz.
What is true: the browser model beats MMS-1b and Whisper on OpenSLR-54 and CV17 and runs at RTF ≈ 0.05 on one WASM thread.

## Diagnosis
Architecture/KD tweaks give 1–3 WER each; the 105 h corpus is the ceiling (tiny_kd plateaued, base_kd dev 38.9). The real lever is **more real, diverse,
conversational labelled speech**. The box already holds the *official IndicVoices-Nepali* archives (CC-BY-4.0, human-verified): v4 + v5 (done),
v1 (22 GB) + v2 (35 GB) downloading at ~8 MB/s. They were never used for training.

## What was built this sprint
* `shrota3/train.py`: `init_ckpt` (fine-tune from a checkpoint incl. KD heads) and `kd_partial` — clips without teacher targets
  (the IndicVoices gold audio) train with CTC + InterCTC only, KD loss masked per sample (`shrota3/kd.py::kd_loss(ok=…)`). Smoke-tested on the GPU box.
* `scripts/iv_chain.sh` (detached, logs `/work/logs/ivchain_*.log`): wait downloads → `prepare_indicvoices.py` (speaker-disjoint train/dev_iv/test_iv, text-overlap
  exclusion, 4 leak checks) → **abort unless all leak checks = 0** → SIGTERM the exploratory runs (they checkpoint) → build LM from clean train text →
  `configs/iv_base.json` (fine-tune base_kd, 18 k steps) → frozen eval incl. `test_iv` → ONNX int8 → dev-only LM tuning.
* `scripts/web_release.py`: browser release (int8 ONNX, pruned CSR word-3-gram, tokenizer, CMVN, 12 unseen test clips with Python reference outputs, parity vectors).
* `scripts/ship_asr.py` (armed via `/work/ship_watch.sh`): rebuilds the *currently shipped* model on the same frozen sets incl. `test_iv`, ships to the private `asr` repo only if
  **legacy mean WER regresses ≤ 1.0 abs AND test_iv WER improves**, runs the JS parity tests, pushes `model/`+`samples/` (latest model only) and uploads to public HF `shrota-v3/web/<tag>`.
* Private repo `NikitHamal/asr`: static site (mic/upload, Devanagari + Romanized standard/casual, beam+LM toggle, live sample WER, benchmark table), vendored ORT-Web (WASM, 1 thread — no COOP/COEP needed),
  `npm test` JS↔Python gate (greedy identical on 12/12 clips; romanizer 16/16 vectors; beam within tolerance — see test comment).
* ORT-Web WASM EP verified in node on the int8 model: greedy output identical to native ORT, 0.38 s for 8 s audio.

## Open / not claimed
* The IndicVoices run has **no result yet** — do not quote a number until `reports`/`lm_eval.json` of `iv_base` exist.
* GitHub Pages is **not enabled**: the account is on the Free plan (API: "plan does not support Pages for this repository"). Workflow `.github/workflows/pages.yml` is committed; it deploys as soon as the plan is upgraded or the repo is made public.
  Until then: `git clone https://github.com/NikitHamal/asr && cd asr && python3 -m http.server`.
* No headless-browser run of the page was possible in the dev sandbox (missing system libs); the JS modules were verified in node + ORT-WASM instead. First real-browser load is still to be eyeballed.
* Beam decoding is offline-only in the web build (no 320 ms streaming UI); streaming remains in the Python/ONNX paths.
* Teacher is not fine-tuned on IndicVoices; a stronger teacher + KD on IV audio is the next step if the gated ship shows a gain.
