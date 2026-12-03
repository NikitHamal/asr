# Shrota post-mortem — why the tiny-ASR attempts failed (evidence-ranked)

Method: full read of `shrota/`, `scripts/`, `eval/`, git history (v1 → v2), the v1 forensic autopsy, and *re-measurement on the CPU box*
(`scripts/build_shards.py`, `scripts/prep_features.py` → `reports/data_audit.json`, `reports/prep_report.json`).
Everything marked **[measured]** was computed on the 20-core / 160 GB MoLab CPU box on 2026-12-02.

## 0. The honest bottom line
"No errors on any audio" is not achievable by any ASR system — human transcribers disagree with each other on Nepali spelling
(hraswa/dirgha, chandrabindu, ङ/न, numerals), and FLEURS/SLR54 references are themselves inconsistent. What *is* achievable, and what
every number in this repo is now defined against:
* strict WER/CER **and** orthography-lenient WER (`shrota3/metrics.py`) on **frozen, speaker- and sentence-disjoint** test sets;
* a high-accuracy teacher (w2v-BERT 2.0 CTC) to set the ceiling, and edge students distilled/pseudo-label-trained towards it;
* every claim carries its split, normalisation and decoder.

## 1. Root causes, ranked

| # | Root cause | Evidence | v3 fix |
|---|---|---|---|
| 1 | **Fully causal encoder, no look-ahead, in every model** (v1 + v2). Streaming was baked into the *training objective*; there is no offline mode. Literature (U2/WeNet, streaming Conformer-T) reports typically ~15–50 % relative WER loss for strictly causal vs. full-context encoders; for a tiny model on little data the gap is larger. | `shrota/conformer.py`: attention masks `rel_pos > 0`, causal convs, causal subsampling. | Dynamic-chunk training (full context 50 %, chunks of 160/320/640 ms otherwise): **one model, offline-best + streaming** (`ShrotaCTC.forward(chunk=…)`, unit-tested for no future leakage). |
| 2 | **Under-training / wrong budget.** v1 autopsy: 57.2 % WER / 27.4 % CER *on the training set*. | `eval/v1_autopsy.md` check 1. Base v1 stopped at 6 k steps. | 150 k-step cosine schedule, EMA, exact resume; GPU throughput probe (`gpu_preflight.py`). |
| 3 | **Broken transducer loss (v1)**: encoder output `.detach()`ed into the joint, joint trained with CE on non-blank targets only → pure TDT 97.6 % WER; v2 replaced it with a python-loop `rnnt_loss_exact` (O(T·U) python, unusable at scale). | `shrota/tdt_ctc.py`; v1 behaviour documented in `eval/v1_autopsy.md` (pure TDT 97.59 % WER). | CTC + self-conditioned InterCTC only (ONNX-trivial, fast, no custom lattice code). RNN-T is a *later* option on top of a trained encoder. |
| 4 | **Evaluation traps** (the biggest reason "failed" and "worked" were indistinguishable): <br>(a) the *Conversational* and *Vedic "gold"* sets are the **top-agreement slice of the private mined/pseudo-labelled data**, not speaker-disjoint from training (`scripts/build_datasets.py` L331-337); <br>(b) SLR54 split by speaker only — **[measured] 45.4 % of SLR54 clips repeat another clip's sentence** (unique-text ratio 0.5465), so a speaker-disjoint split still leaks sentences; <br>(c) FLEURS **dev** oversampled 8–16× into training; <br>(d) the baseline table compares against Whisper-small at 244 % WER (hallucination / no language forcing / no normalisation) and MMS-1b at 31 % FLEURS WER (better than Shrota's 51.9 %) while the text claims "outperforms". | `scripts/build_datasets.py`, `scripts/train_base_v2.py` (batcher oversampling), README §3. | `scripts/build_shards.py`: speaker-disjoint **and** sentence-disjoint dev/test, one clip per sentence in eval, 5 leak gates written to `data_audit.json` and re-checked by `gpu_preflight.py`; test splits never in any training split; private mined data excluded until a verified teacher re-transcribes it. |
| 5 | **Augmentation bugs**: SpecAugment masks were drawn **once per batch** (same `f0`,`t0` for all utterances) and speed perturb used one factor per batch via mel interpolation. | `apply_spec_and_mic_augment` in `train_base_v2.py`. | Per-utterance vectorised SpecAugment (`data.spec_augment`, unit-tested "masks differ per sample"); waveform-domain speed 0.9/1/1.1, gain, white noise (SNR 15–35), babble (SNR 10–25). |
| 6 | **Capacity vs. data**: 13 M / 3 M params from scratch on ~105 h of one crowd-sourced *read-speech* domain (SLR54 = 94 % of data). Cannot reach FLEURS-grade robustness regardless of loss fixes. | **[measured]** train = 146,478 clips / 105.6 h / 1,968 spk / 82,323 unique sentences. | Teacher (w2v-BERT 2.0, 4.5 M h pre-training) + pseudo-labelled/verified extra audio; edge models trained on teacher-verified data (Stage C). |
| 7 | **Hand-rolled tokenizer**: greedy longest-match over a 1,024 mix of whole words/akshara n-grams, no probabilistic model; `<unk>` re-encoding at batch time. | `shrota/tokenizer.py`. | SentencePiece unigram, 512 pieces, blank = id 0 (`shrota3/tokenizer.py`). |
| 8 | *Not a cause (claim refuted):* "8× subsampling frame starvation". | **[measured]** at 25 Hz (4×): frames/token mean 7.28, p05 3.0, **0.0 % CTC-infeasible** (vocab 512); even 12.5 Hz would give mean 3.6. | Keep 4× (40 ms) — cheap and safe, but not the bottleneck. |
| 9 | **Metric mismatch**: Shuddha "WER 29.8 → 11.1 %" is measured on *synthetically corrupted* text, not ASR output; punctuation F1 on 4 domains of different label quality. | `eval/shrota_shuddha.json`. | Headline = ASR WER on frozen tests. Post-processing reported separately, never added to headline. |
| 10 | **Hosting/ops**: GPU boxes were reaped mid-run (HTTP 410 seen in TransliterationLM history); v2 checkpoints only synced at the end. | `TransliterationLM/TRANSLITERATION_STATUS.md` sessions 10-15. | SIGTERM-safe atomic checkpoints every 500 steps, exact (epoch, batch) resume, throttled HF sync, `gpu_launch.sh` idempotent. **Blocker found today:** HF *private* storage quota is full (`Private storage limit reached for user NikitHamal`) — see GPU_RUNBOOK. |

## 2. Dataset facts that change the plan **[measured]**
* SLR54 cleaned: 156,763 decodable clips (1,142 decode failures), 54.65 % unique sentences.
* After speaker+sentence split and quality filters: train 146,478 clips (105.63 h); dev_slr54 1,000 (11 spk); test_slr54 2,000 unique sentences (20 spk);
  excluded: 6,270 (eval speakers), 3,940 (sentence overlap), 327 (chars/sec out of 2–35), 80 (script ratio < 0.8).
* FLEURS `ne_np`: 3,332 / 305 / 726 clips, **0 sentence overlap** between splits; CV17 ne: 283 clips (test only).
* All five leak gates = 0 (`reports/data_audit.json`).
* Tokenizer (SLR54 train text): vocab 256/512/1024 → 4.94 / 3.94 / 3.15 tokens/s.

## 3. What was *not* wrong
Feature front-end (80-mel, 25/10 ms, global CMVN) and the ONNX INT8 export path were sound (streaming parity < 1e-4 is verified in `tests/test_streaming_onnx.py`);
v3 keeps the same front-end so the existing browser/Android feature code stays valid.
