# transliterationlm

> **New to this?** Start with [`guide/`](guide/README.md) (plain-language docs). **Benchmark trust audit:** [`eval/bench_vs/AUDIT.md`](eval/bench_vs/AUDIT.md). One chart for everything: [`all_in_one.png`](eval/bench_vs/charts/all_in_one.png).

Super-tiny on-device **Romanized Nepali / Hinglish → Devanagari** transliteration with a **Byakaran (व्याकरण) mode** for NEBians (web + Android).

| | |
|---|---|
| model | char-level encoder-decoder Transformer (`m160`), **1.89 M params** |
| shipped size | **2.11 MB** int8 ONNX (encoder + decoder) + 1.74 MB frequency lexicons (fp32 would be 7.7 MB) |
| latency | see `eval/js_parity_test.txt` (Node, ONNX int8, CPU, per word) |
| train data | 1,192,858 deduplicated pairs (ne+hi), see `data/AUDIT.md` |

## Results (held-out; model = m160, torch fp32 vs exported int8 ONNX)
Word-level (single word, greedy/beam-5). CER = char error rate of top-1.

| test set | n | top-1 | top-3 | CER | top-1 + Byakaran lexicon rerank | top-1 int8 ONNX |
|---|---|---|---|---|---|---|
| test_human_ne (ne) | 4,075 | 62.3% | 80.9% | 0.092 | 59.3% | 62.1% |
| test_human_hi (hi) | 9,980 | 52.1% | 75.6% | 0.122 | 49.7% | 51.9% |
| test_unseen_synth (ne) | 4,863 | 84.4% | 95.9% | 0.029 | 86.2% | 84.3% |
| test_unseen_synth (hi) | 3,976 | 66.5% | 87.4% | 0.076 | 69.6% | 67.1% |

### Hand-written Byakaran / student-typing benchmark (never trained on at pair level)
| category | n | top-1 | top-3 | top-1 Byakaran rerank | int8 ONNX rerank |
|---|---|---|---|---|---|
| ne/hraswa_dirgha | 58 | 94.8% | 100.0% | 94.8% | 94.8% |
| ne/chandrabindu_anusvara | 32 | 84.4% | 93.8% | 90.6% | 90.6% |
| ne/panchham_varna | 18 | 83.3% | 100.0% | 83.3% | 83.3% |
| ne/halanta_conjunct | 42 | 88.1% | 100.0% | 95.2% | 95.2% |
| ne/vibhakti_joining | 26 | 88.5% | 100.0% | 96.2% | 96.2% |
| ne/student_slang | 49 | 85.7% | 95.9% | 89.8% | 89.8% |
| hi/hinglish_words | 53 | 73.6% | 94.3% | 83.0% | 83.0% |

### Sentence level (word error rate after punctuation normalisation)
| set / mode | n | WER | exact sentence |
|---|---|---|---|
| ne_sentences/fast | 47 | 0.393 | 25.5% |
| ne_sentences/byakaran | 47 | 0.237 | 40.4% |
| hi_sentences/fast | 14 | 0.167 | 57.1% |
| hi_sentences/byakaran | 14 | 0.083 | 71.4% |
| dakshina_hi_sentences/fast | 3000 | 0.275 | - |
| dakshina_hi_sentences/byakaran | 3000 | 0.336 | - |

int8 ONNX (python ORT, reference engine):

| set / mode | n | WER |
|---|---|---|
| ne_sentences/fast | 47 | 0.399 |
| ne_sentences/byakaran | 47 | 0.237 |
| hi_sentences/fast | 14 | 0.200 |
| hi_sentences/byakaran | 14 | 0.083 |
| dakshina_hi_sentences/fast | 300 | 0.275 |
| dakshina_hi_sentences/byakaran | 300 | 0.338 |

**Honest notes**: Dakshina has no Nepali (only `hi`); Nepali human-gold = Aksharantar `nep` valid/test (not student slang). The student-slang/Byakaran numbers come from a small hand-written benchmark (see `data/handcrafted.py`) and overlap in *vocabulary* with training (pair-level held out). Human-gold top-1 is limited by genuine ambiguity (hraswa/dirgha, ट/त, ङ/न) of a single reference spelling. Kotlin engine is a line-by-line port of the Node-verified JS engine but was **not compiled/run in this sandbox**.

## Repo map
- `data/` pipeline (`fetch_sources.py`, `romanize.py`, `handcrafted.py`, `build_corpus.py`, `finalize.py`, `audit.py`), `data/gold/` splits, `data/AUDIT.md`
- `model/` (`tlm.py`, `train.py`, `evaluate.py`, `export_onnx.py`, `onnx_backend.py`, `engine.py`, `make_parity.py`)
- `artifacts/` quantized ONNX + vocab + lexicons;  `web/` JS runtime + demo;  `android/Transliterator.kt`
- `monitor/` live marimo dashboard cards, `scripts/` launch scripts, `eval/` result JSONs, parity cases, curves

## Use
Web: copy `artifacts/*` to `web/model/`, serve `web/`. Android: copy artifacts to `assets/translit/`, `Transliterator.fromAssets(ctx).transliterate("ma ghar jaanchhu")`.
Modes: `fast` (greedy, keystroke autocomplete `suggest()`), `byakaran` (beam-5 + lexicon prior + hraswa/dirgha snapping + vibhakti joining + danda + Devanagari digits; English/ALLCAPS/#tags/URLs stay Latin).

## Real romanized-Nepali data (v4 plan, 2026-12-02)
`data/fetch_romanized_ne.py` audits & decontaminates every public romanized-Nepali source we could find (6 rejected with evidence), `data/romanized_ne/build_romanized_mix.py`
builds 431,263 clean extra word pairs (21,950 held-out words banned), and `model/train.py --extra romanized_mix.tsv.gz --extra_w 0.4` consumes them.
See [`plan/PLAN_V4_ROMANIZED_AND_ASR_LINK.md`](plan/PLAN_V4_ROMANIZED_AND_ASR_LINK.md) and [`data/romanized_ne/AUDIT.json`](data/romanized_ne/AUDIT.json). Tests: `tests/test_romanized_mix.py`.
