# 01 · State of play (2026-12-03)

All numbers: **strict WER / CER %** (NFC, no punctuation/danda/ZWJ, digits→Devanagari; see `02_…`) on the **frozen** test
sets, offline full-context decoding unless stated. Source files are in `../evidence/` (regenerate tables with
`python3 evidence/make_tables.py`).

## 1. Headline table (test sets; speaker- and sentence-disjoint from training)

| system | params / size | OpenSLR-54 (n=2000) | FLEURS ne_np (n=726) | Common Voice 17 ne (n=283) | notes |
|---|---|---|---|---|---|
| **Shrota-Base v3 KD + pruned 3-gram beam** (LIVE site) | 18.8 M / 21.6 MB int8 + 29 MB gz LM | **34.99 / 21.94** | **36.71 / 14.16** | **42.99 / 14.47** | beam 16, α .15, β 2.0 tuned on dev only |
| Shrota-Base v3 KD, greedy (web build) | same | 37.01 / 22.87 | 38.99 / 14.80 | 48.94 / 16.08 | `evidence/web/base_kd/lm_eval.json` |
| Shrota-Base v3 KD, greedy (step 36 k harness) | same | 37.17 / 23.00 | 39.06 / 14.87 | 49.44 / 16.08 | `evidence/base_kd/test_results.json` (tiny numeric differences vs. row above = different eval pass/EMA snapshot; both on record) |
| Shrota-Base v3 KD, 320 ms **streaming** | same | 41.45 | 44.22 | 52.50 | same weights, chunked attention |
| Shrota-Tiny v3 KD (browser/phone) | 5.1 M / 6.6 MB int8 | 39.98 / 24.44 | 43.27 / 17.10 | 53.25 / 17.59 | RTF 0.0018 (1 thread, native ORT) |
| Shrota-Tiny v3 (CTC only, no KD) | 5.1 M | 41.37 / 25.27 | 46.19 / 18.66 | 56.63 / 19.67 | KD gain ≈ 1.4 / 2.9 / 3.4 WER |
| Shrota-Base v3 (CTC only, early snapshot 13.4 k steps) | 18.8 M | 40.38 / 24.83 | 44.02 / 17.06 | 53.76 / 18.20 | |
| w2v-BERT-2.0 CTC teacher (24 L fine-tuned) | 580 M, server only | 32.25 / 19.72 | **25.05 / 7.60** | 36.67 / 8.58 | greedy; not browser-sized (int8 ≈ 600 MB) |
| MMS-1b-all (npi, zero-shot) | 1 B | 73.23 / 40.08 | 31.29 / 8.53 | 52.75 / 16.42 | same normaliser |
| Whisper-large-v3 / small (zero-shot) | — | 98.0 / 150.5 | 89.8 / 121.2 | 81.4 / 113.9 | hallucination/language forcing issues; weak baselines |

Reading: the edge model beats MMS-1b-all on OpenSLR-54 and CV17 (in-domain advantage: it was trained on SLR54 speakers' domain),
but is **5 WER worse than MMS and 11 worse than our teacher on FLEURS** (out-of-domain read news speech). CER on SLR54 is surprisingly
high (22–25 %) relative to WER 35–37 % and relative to FLEURS (CER 14 % at WER 37 %) — this is probably noisy/inconsistent SLR54 references
(spelling variation hraswa/dirgha, etc.) but was **never investigated at utterance level** → open item (see `06_…`).

## 2. What exists where
| artefact | where | in this pack? |
|---|---|---|
| Source code, configs, tests | `../code/` | yes |
| Shrota-Base v3 KD INT8 ONNX + tokenizer + CMVN + pruned LM + 12 sample WAVs | public `NikitHamal/asr` (`model/`, `samples/`) and HF `NikitHamal/shrota-v3/web/base_kd` | yes (`shrota-v3-base-kd-*.zip`) |
| Shrota-Tiny v3 KD INT8 ONNX (6.6 MB) | HF `shrota-v3/tiny_kd/export` | yes (`shrota-v3-tiny-kd-int8.zip`) |
| v2 streaming ONNX family (Base 13.8 MB, Tiny 3.5 MB, Shuddha 1.8 MB, 4-gram LM) | `Shrota` repo `docs/models/` | yes, **legacy** (`shrota-v2-legacy-*.zip`) |
| PyTorch checkpoints (tiny, tiny_kd, base, base_kd, base256_kd, char_base_kd, wide_kd, iv_mid, iv_base; fp16/EMA) | HF `NikitHamal/shrota-v3` (public) | no — too large; listed in `../evidence` configs/curves |
| w2v-BERT-2.0 teacher: stage-1 `teacher/`, stage-2 `t24/` (best dev WER 32.14), stage-3 `t24b/` (at ≈ step 6650/8000 when the box died) | HF `NikitHamal/shrota-pro-ckpt` (public) | no (≈ 1–2 GB each); logs are in `../evidence/logs/` |
| Training waveform caches, IndicVoices raw archives | were on the GPU boxes | **lost** (rebuild scripts in `code/scripts/`) |
| Mined private conversational / Vedic audio | private, not in any repo here | no (and must stay out of frozen dev/test) |

## 3. Experiments run (dev numbers; the test split was only touched for the 4 runs in §1)
See `../evidence/RESULTS_TABLES.md` §C. Highlights:
* KD from the w2v-BERT teacher is the biggest lever for small models (tiny: dev best 44.6 → 41.9; base 42.7 → 38.9).
* Bigger edge models (base256_kd, wide_kd) did **not** beat base_kd on dev (39.97 / 39.76 vs 38.91); char-level base_kd was worse (43.5).
* Fine-tuning base_kd with IndicVoices (human-verified, CC-BY-4.0; `iv_base`, 18 k steps, CTC-only on IV audio, partial KD) lowered
  **dev_fleurs from 39.6 → 36.4** greedy, with dev_slr54 38.2 → 37.8 and dev_iv 40.4 — i.e. diverse real speech is the real lever.
  (dev subsets differ in size between runs — 600 vs 400 SLR54 utterances — so the SLR54 comparison is approximate; FLEURS dev is the same 305 clips.)
  **No frozen-test number for iv_base is recorded anywhere in the repo**; it was never shipped. Re-evaluating it on the frozen test
  sets (+ `test_iv`) is the first cheap win if a GPU/CPU with the checkpoint is available.
* 8-layer then 16-layer *pruned teacher students* (sprint 6/7): the 8-layer plateaued far above Base (dev ≈ 49–53 WER); the 16-layer
  run was interrupted twice by box loss. Unresolved.
* Pro-teacher stage 2 (`t24`: clean 105.6 h + IndicVoices v1/v2/v4/v5 = 312 h, 4 k steps): dev_slr54 36.7 / dev_fleurs 27.1; stage 3
  (`t24b`, + IndicVoices v3 → 445 h total train) incomplete.

## 4. What may be claimed
* ✔ "Shrota-Base v3 KD + 3-gram beam: 35.0 / 36.7 / 43.0 WER on OpenSLR-54 / FLEURS / CV17 frozen test sets, 21.6 MB int8, runs in a browser."
* ✔ "Beats MMS-1b-all and Whisper zero-shot on OpenSLR-54 and CV17 under a shared normaliser."
* ✘ "Best Nepali ASR", "outperforms Whisper/MMS" in general, any v2 number, any Ampixa/Namche comparison, any claim on conversational/Vedic audio
  (no clean gold exists for them).
* ✘ INT8 frozen-test WER equality vs fp32 is **not measured** (only argmax agreement 100 % on a probe set; max |Δ| log-prob 0.98 for base int8).
