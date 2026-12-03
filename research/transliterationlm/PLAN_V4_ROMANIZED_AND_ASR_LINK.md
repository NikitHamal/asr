# TransliterationLM — v4 plan: real romanized-Nepali data + link to Shrota ASR

Status read (full repo + 43 session logs): 1.89 M-param char seq2seq (m160) + lexicon/hybrid/dual-core runtimes in JS/Python/Kotlin, ship_v3 gates met, human-ne top-1 ≈ 67 %
(capped by single-reference ambiguity), Byakaran sentences WER 0.023 on a small benchmark. The model side is mature; the **data side** was the weak point the owner flagged:
almost all Roman text was *generated* by our typist simulator, and no real romanized-Nepali corpora were ingested.

## 1. What was found and ingested today (`data/fetch_romanized_ne.py`, audit in `data/romanized_ne/AUDIT.json`)
| Source (HF) | Kind | Rows kept | Verdict |
|---|---|---:|---|
| `sabin1234/NEPALI_TO_ROMANIZED_WIKIPEDIA` | machine sentence pairs | 280,142 sentences → 411,418 aligned word pairs (capped) | usable, **low trust** (doubled-vowel machine style) |
| `dipeshch71/nepaliflow-…` | word pairs | 19,999 | silver, down-weighted |
| `rajeshrai577/roman-to-nepali-dataset` | human sentence pairs | 29 unique of 500 (423 duplicates) | eval-style only |
| `amirpoudel/restaurant-nepali-roman-reviews` | human roman-only | 78 | roman robustness text |
| `dineshkarki/roman-nepali-alpaca-sharegpt` | LLM roman-only | 13,833 | style/prior text |
| rejected: Boredoom17/Nepali-Flow-Roman (Maltese/Estonian junk), cloudfrm-site / himalaya-ai *-roman-pretrain (22 GB re-mix), Sameer108 (code-mixed, no target), BarshaKC (Roman→English) | — | 0 | evidence in AUDIT.json |

Decontamination: 21,950 held-out native words (val/test human + unseen-synth + Byakaran) banned; 164 k Devanagari 5-grams and 19.8 k roman strings of all test sets blocked at fetch.
Result: **431,263 clean extra rows** (`data/romanized_ne/build_romanized_mix.py`), consumable by the unchanged trainer via the new `--extra` flag.
HF private storage was full, so data is reproducible by script (≈1 min), not mirrored.

## 2. Honest finding
Real human-typed Roman↔Devanagari pairs are rare on the Hub (< 100 usable sentence pairs). Therefore:
* scale realism with the existing 4-profile typist romanizer on **real Devanagari text at scale** — `IRIIS-RESEARCH/Nepali-Text-Corpus` (≈10 GB news) and `Sakonii/nepalitext-language-model-dataset` — instead of the 32 k Wikipedia articles used so far (vocab/frequency prior grows ≈ 20×);
* keep every real human set (Aksharantar `nep` valid/test, Byakaran, rajesh/restaurant) **eval-only**;
* treat machine-romanised Wikipedia as a regulariser (weight 0.2–0.4), never as the headline training signal.

## 3. GPU experiments (when the GPU box is up; each is one command, same trainer)
```bash
python data/fetch_romanized_ne.py --out /work/tlm/romanized_ne
python data/romanized_ne/build_romanized_mix.py --raw /work/tlm/romanized_ne --out /work/tlm/romanized_ne
python model/train.py --name m160_rom04 --d 160 --h 5 --enc 3 --dec 3 --ff 480 --epochs 40 --extra /work/tlm/romanized_ne/romanized_mix.tsv.gz --extra_w 0.4
python model/train.py --name m160_rom00 --d 160 --h 5 --enc 3 --dec 3 --ff 480 --epochs 40                      # control (same seed)
python model/evaluate.py ...   # test_human_ne top-1/top-3/CER, test_unseen_synth, Byakaran, sentence WER (existing harness)
```
Ablation grid: `--extra_w ∈ {0, 0.2, 0.4, 1.0}` × seeds {0,1,2}. Promote only if test_human_ne top-1 **and** Byakaran sentence WER do not regress and the existing `tests/test_no_cheat_decontam.py` still passes.

## 4. How TransliterationLM serves Shrota (Nepali ASR)
1. **LM text**: romanized chat/social text typed by Nepali users is a large share of real writing; the TLM turns it into Devanagari so Shrota's word n-gram LM (`Shrota/scripts/build_lm.py`) sees conversational vocabulary that news text lacks. Run `Engine.byakaran` over roman-only corpora (`roman_only.tsv.gz`) → Devanagari sentences → LM text (sentence-exact decontaminated against ASR dev/test).
2. **Spelling canonicalisation**: the TLM's skeleton keys (hraswa/dirgha, chandrabindu) are the same folds as Shrota's `lenient_key`; use TLM's canonical-spelling snapping as the optional post-processor and report it *separately* from raw ASR WER.
3. **Code-switch**: English/ALLCAPS keep-rules in the TLM define which Latin tokens the ASR tokenizer must keep (Shrota's normaliser keeps a–z).
