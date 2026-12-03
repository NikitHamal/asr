# 02 · Data, splits, leak policy, metrics

## 1. Corpora (all public except the explicitly excluded private set)
| corpus | licence | use | notes |
|---|---|---|---|
| OpenSLR-54 (SLR54) Nepali ASR, "cleaned" | CC-BY-SA-4.0 | train + dev + test | 156,763 decodable clips (1,142 decode failures). Crowd-sourced read speech. **Only 54.65 % unique sentences** (45.4 % of clips repeat another clip's sentence) → a speaker-only split leaks text. |
| Google FLEURS `ne_np` | CC-BY-4.0 | train (official train only) / dev / **test** | 3,332 / 305 / 726 clips; 0 sentence overlap between official splits. Test = 726 clips but only 343 unique sentences (several speakers per sentence). |
| Common Voice 17 `ne` | CC0 | **test only** | 283 clips. Tiny → high variance (±~2.5 WER at 95 % CI is plausible). |
| IndicVoices Nepali (AI4Bharat, official archives v1–v5) | CC-BY-4.0, human-verified | train (+ own dev_iv/test_iv) | long recordings + JSON segments; sliced by `scripts/prepare_indicvoices.py`; v3 added as *train-only extension* (`scripts/box/iv3_prep.py`). |
| LM text: train transcripts + `IRIIS-RESEARCH/Nepali-Text-Corpus` / `Sakonii/nepalitext-language-model-dataset` | various | n-gram LM | sentence-exact decontaminated against all dev/test (`scripts/build_lm.py`). |
| **Private mined conversational / Vedic-chant audio** | private | **EXCLUDED** | references are agreement-filtered *pseudo-labels* (possibly TTS-derived); the old "gold" conversational/Vedic columns were slices of it and were **not** speaker-disjoint from training. May only ever be a *training-only* ablation, never in dev/test. |

## 2. Splits produced by `scripts/build_shards.py` (`reports/data_audit.json`)
| split | clips | hours | speakers | unique texts |
|---|---:|---:|---:|---:|
| train (SLR54 + FLEURS train after filters) | 146,478 (cache total 146,328 per frozen summary) | 105.63 | 1,968 | 82,323 |
| dev_slr54 | 1,000 | 0.63 | 11 | 1,000 |
| dev_fleurs | 305 | 0.91 | 146 | 146 |
| test_slr54 (frozen) | 2,000 | 1.23 | 20 | 2,000 |
| test_fleurs (frozen) | 726 | 2.28 | 343 | 343 |
| test_cv17 (frozen) | 283 | 0.27 | 283 | 283 |
| excluded: eval-speaker clips / text overlap / bad rate / bad script | 6,270 / 3,940 / 327 / 80 | — | — | — |

IndicVoices-extended train (IV v1/v2/v4/v5 = 312 h total with clean; + v3 → **445.09 h, 310,805 clips**). IV dev/test: `dev_iv`, `test_iv`
(v3 round: 2,121 / 2,494 accepted clips). v3 train rows dropped: 4,615 (eval-speaker) + 10,968 (eval-text).

### Leak gates (must all be 0 — `gpu_preflight.py` / `prep_chain.sh` abort otherwise)
Clean cache: speaker overlap train vs dev/test_slr54; text overlap train vs {test_fleurs, test_slr54, dev_slr54, test_cv17} — all **0** (`reports/data_audit.json`).
IV cache: speaker overlap, text overlap, frozen dev/test changed vs `cache_iv`, v3 train rows in eval text — all **0** (`evidence/logs/iv3_prep.log`).
Caveat: gates are exact-string after normalisation; **near-duplicate sentences** (spelling variants) are not detected. A fuzzy/char-n-gram
dedup of train vs test would be a worthwhile extra audit (open item).

## 3. Text normalisation (`shrota3/text.py`, shared by train targets and metrics)
NFC → delete ZWSP/ZWNJ/ZWJ/WJ/BOM → lower-case → ASCII digits → Devanagari digits → drop danda `।॥॰` → replace everything outside
`[\u0900-\u097f a-z]` by space → collapse spaces. Latin letters are kept (code-switching), punctuation is not scored.

## 4. Metrics (`shrota3/metrics.py`)
* **Strict WER / CER** = exact Levenshtein on normalised word / character sequences (pure Python). **Headline metric.**
* **Lenient WER**: same after folding ी/ि, ू/ु, ँ/ं, ई/इ, ऊ/उ, nukta removal, ङ/ञ→न, ष→श. It measures how much of the error is orthographic noise.
  Observed gap strict→lenient is only ~0.7–2 points, so spelling variation is *not* the dominant error source.
* Sentence-exact %, `nonblank_rate` (fraction of non-blank CTC frames, a collapse detector), 320 ms-streaming WER (chunked attention).
* Dev numbers use subsets (`dev_max` 600 or 400 utterances for SLR54; all 305 FLEURS). Dev ≠ test. Dev was used for checkpoint selection,
  LM α/β/beam tuning (`evidence/web/base_kd/lm_eval.json` `dev_grid`) and nothing else.

## 5. Baseline fairness rules
Same frozen sets, same normaliser for hypotheses and references, language forced where the model supports it (Whisper `ne`). Zero-shot baselines were not
fine-tuned on SLR54, so in-domain comparisons on SLR54/CV17 favour Shrota. The Whisper results (98–150 % WER) show hallucination/insertion and are weak
baselines; MMS-1b-all (31.3 FLEURS) is the honest strong reference. Ampixa/Namche: no public model/API → no claim.

## 6. Rules for any new experiment
1. Never add anything to dev/test; rebuild caches only with the committed scripts and re-verify all leak gates = 0.
2. Pseudo-labelled data → training-only ablation, *after* the clean baseline is beaten, kept only if it lowers WER on clean unseen audio
   (`test_slr54`, `test_fleurs`, `test_cv17`, `test_iv`), reported with the clean baseline next to it.
3. Pick checkpoints/LM weights on **dev**; touch test once per candidate, report all candidates you touched.
4. Report seeds when differences < ~1 WER (TLM experience: 3-seed sd ≈ 0.4 pt; CV17 n=283 is very noisy).
