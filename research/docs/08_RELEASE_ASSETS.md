# 08 · Release assets (GitHub release `handoff-2026-12-03` in public `NikitHamal/asr`)

Every zip is **< 15.5 MB** (so each can be attached to a chat with a 16 MB upload limit). Nothing here needs the internet.

## A. Code + docs (≈ all text; attach this one first)
`shrota-handoff-code-docs.zip` — the whole `research/` tree of the `asr` repo: `docs/` (this folder), `plan/`, `reports/`, `eval/`, `evidence/` (configs, test results, gz'd training curves, teacher/pipeline logs, generated tables), `code/` (full Shrota source incl. `shrota3/`, `shrota/`, `scripts/`, `configs/`, `tests/`, `web_frontend_pro/`, `android/`, `offline_demo/`), `transliterationlm/` (TLM docs & benchmark tables) **plus** the browser app sources (`site/`: HTML/JS/CSS). Its checksum is in `SHA256SUMS.txt` of the release (a zip cannot contain its own hash).

## B. Model zips (each independently downloadable; multi-part sets = raw byte chunks that you concatenate)
| file | bytes | size | contents | sha256 |
|---|---:|---:|---|---|
| `shrota-v3-tiny-kd-int8.zip` | 5,237,929 | 5.24 MB | Shrota-Tiny v3 KD int8 ONNX (5.1 M, 6.6 MB) + tokenizer, CMVN, config, test results, demo script. Self-contained. | `82fd3aa5f3cf0bbae1dc0d10472540d826f9af3b173bed581e1a9694e9d27359` |
| `shrota-v3-base-kd-int8-model_part1of2.zip` | 8,842,967 | 8.84 MB | Shrota-Base v3 KD int8 ONNX (21,573,046 B) — raw bytes part 1/2 (+ reassemble script). Needs part 2. | `570cfdcc5ebf84d67fb9d8812c446694cb47ead77c2ab578b06d3a8b7b55c69f` |
| `shrota-v3-base-kd-int8-model_part2of2.zip` | 8,513,273 | 8.51 MB | … part 2/2. | `307c919e17b66bd941dc080a5f25a38dd94bcab3dc2c017e47689ae88083f6cb` |
| `shrota-v3-base-kd-support-and-samples.zip` | 1,302,628 | 1.30 MB | Tokenizer, CMVN, meta, configs, frozen-test results (greedy + beam/LM), 12 unseen test WAVs + refs, parity vectors, demo script + verified demo output. | `8c30ed6df123899c32dbb7a7c8fd515924f9fa031bb16327d7e95e0a16bf53d9` |
| `shrota-v3-lm-3gram_part1of2.zip` | 14,232,838 | 14.23 MB | Pruned word 3-gram LM `lm.json.gz` (29.3 MB; optional, for beam search) — part 1/2. | `326872353d9b623638432f904b55380e124e815a11513244ba56163e98ec9b51` |
| `shrota-v3-lm-3gram_part2of2.zip` | 13,523,644 | 13.52 MB | … part 2/2. | `5109e05bcd4833c2838225fa8c4983076f0b2c283a63de73411122223cea867e` |
| `shrota-v2-legacy-base-streaming-int8.zip` | 11,702,852 | 11.70 MB | LEGACY v2 streaming Base (encoder+decoder int8 ONNX, manifest, 1,024-token tokenizer, CMVN). Accuracy claims retracted. | `8f51c5029b820b29fe2f6e9685e8a5fa8bab210f5a602d8f576655f76dfc59d1` |
| `shrota-v2-legacy-tiny-shuddha-lm.zip` | 5,108,036 | 5.11 MB | LEGACY v2 Tiny streaming ONNX, Shuddha refiner, 4-gram LM, lexicon. | `6d2ed01d12043e53ae8209711290595a03d62fc2dc20b39c3baf9147fee6b57b` |
| `shrota-asr-web-app-no-model.zip` | 2,912,475 | 2.91 MB | The public browser app (HTML/JS/CSS + vendored onnxruntime-web WASM) without the big model/LM/WAV files. | `8391afe49091d8223d00f364b6e751b7710a0779dc7805d3f122a7edd86e2467` |

### What to attach for which task
* *Understand/analyse everything*: A only.
* *Run the shipped model offline*: `shrota-v3-base-kd-int8-model_part1of2` + `part2of2` + `shrota-v3-base-kd-support-and-samples` (+ A for the romanizer).
* *Edge-size model*: `shrota-v3-tiny-kd-int8`.
* *Beam search with LM*: add `shrota-v3-lm-3gram_part1of2` + `part2of2`.
* *Streaming/Android reference*: the two `shrota-v2-legacy-*` zips (+ `code/android/` in A).
* *Browser app*: `shrota-asr-web-app-no-model` + the model/LM/sample zips.

### Reassembling multi-part files
Extract all part zips of one set into one folder. Then `cat model.int8.onnx.part1 model.int8.onnx.part2 > model.int8.onnx` (or `python3 reassemble_model.int8.onnx.py`).
Expected SHA-256 of the assembled files:
* `model.int8.onnx` (21,573,046 B): `2d11980ddf3cc2f6d53cc06b32db1725846f13101cf8ca1320d2210ef3f8c991`
* `lm.json.gz` (29,297,908 B): `b9ef22d6ff370886f55edd700f02587524c51b2d18d7e5108ee8fbe25cc2731b` (`cat lm.json.gz.part1 lm.json.gz.part2 > lm.json.gz`)
* tiny `shrota3_tiny_kd_int8.onnx` (6,610,174 B): `8ad77887fab43aaa3271f5b85c9f1c98b427c3c2c7a0c77bb776f3f6f807b907`

### Not included (too large) — where it lives
FP32 ONNX (75 MB base, 20.6 MB tiny), all PyTorch checkpoints, the 580 M w2v-BERT teacher checkpoints (stage-1 `teacher/`, stage-2 `t24/`, stage-3 `t24b/`), IndicVoices/SLR54/FLEURS audio. Public HF repos: `NikitHamal/shrota-v3` (students + `web/base_kd`), `NikitHamal/shrota-pro-ckpt` (teacher + logs). Listing with sizes: `../evidence/` configs + `01_STATE_OF_PLAY.md`.

## C. How these files were verified (honest)
* Reassembly of both split sets re-checked byte-for-byte against the SHA-256 above after zipping.
* `offline_demo/shrota_onnx_demo.py` run on the 12 sample clips with the base model (strict WER total 30.23 % greedy, saved in `evidence/demo_output_12_samples_standard.txt`) and with the tiny model (33.72 %) — smoke tests only.
* Docs numbers come from JSON/log files in `evidence/`; tables regenerate with `evidence/make_tables.py`. Training/tests were **not** re-run for this pack.
