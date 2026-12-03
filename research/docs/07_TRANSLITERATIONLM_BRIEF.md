# 07 · TransliterationLM (TLM) — brief

Private repo `NikitHamal/transliterationlm` (815 MB working tree incl. launch videos and many eval dumps). **Only docs and benchmark tables are in this pack** (`../transliterationlm/`).
Direction: **typed Romanized Nepali / Hinglish → Devanagari**, on-device (web + Android), with a "Byakaran" (grammar-aware) mode for students. Complements Shrota (which goes speech → Devanagari → Roman).

## Models & runtimes
* Stage-1 neural core `m160`: char-level encoder–decoder Transformer, **1.89 M params, 2.11 MB int8 ONNX** (+1.74 MB frequency lexicons). Variants: `a4kd` (KD'd), `m2`, ctx reranker (`ctx.int8.onnx`), subword LM; the **shipped "hybrid/dual-core" product = 5.4 M params, 9.4 MB** (neural + lexicon prior + context rerank + hraswa/dirgha snapping + vibhakti joining).
* Runtimes in JS (`web/`, `docs/tlm.js`), Python (`model/engine.py`, `onnx_backend.py`), Kotlin (`android/`, **not compiled in sandbox**). JS product-engine parity vs Python: 345/347 sentences, 806/806 word top-1 (2 known ORT float near-ties).
* Training data: 1,192,858 deduplicated pairs (ne+hi): Aksharantar `nep`/`hin` (silver; human-ish subsets used as gold with words banned from training), Wikipedia-ne frequency prior, a stochastic **4-profile typist simulator** (`data/romanize.py`: schwa deletion, chha/xa, hraswa/dirgha collapse, chandrabindu→n, ksh/ks/x, gy/gny…), hand-written Byakaran/slang set. Dakshina has **no Nepali** (only `hi`).

## Benchmarks (read `BENCH_AUDIT.md` before quoting; all single-reference spellings → top-1 capped by ambiguity)
Word level (Roman→Devanagari top-1 %, human-ne / unseen / Byakaran): hybrid shipped 67.8 / 90.6 / 96.2; stage-1 only 63.1 / 85.5 / 84.6; Google Input Tools 34.0 / 52.1 / 75.2; Aananda-giri char-Transformer 58.4 / 44.8 / 73.5;
**fair generalisation row: "hybrid, test words banned from lexicon" 57.9 / 82.8**. Sentence level: Byakaran-47 exact 100 % (in-distribution, hand-written by the owner — treat as a regression test, not a benchmark), real-1000 exact 55.3 % (our own machine-romanised held-out set; in-distribution for us), banned-lexicon 12.2 %.
Reference-fairness caveats: sentence sets with machine-romanised Roman side favour our model; human sets are small (≈ 2.8–4 k words).

## v4 sprint (2026-12-02) — real Romanized data & ASR link (`PLAN_V4_ROMANIZED_AND_ASR_LINK.md`, `SWEEP_RESULTS_V4/V5.md`, `romanized_ne_AUDIT.json`)
* Audited 11 public romanized-Nepali sources: usable = machine-romanised Wikipedia (280 k sentences → 411 k word pairs, *low trust*), nepaliflow (20 k, silver), tiny human sets (rajeshrai577: 29 unique of 500, restaurant reviews 78, roman-alpaca 13.8 k roman-only); 6 sources rejected with evidence. Result: **431,263 decontaminated extra pairs** (21,950 held-out words banned) consumed via `--extra/--extra_w`.
* Findings: real human-typed Roman↔Devanagari pairs are rare; the mix is machine-romanised, so it adds spelling mass but few informal spellings.
* **3-seed study (1.89 M model): no measurable gain** (human_ne top-1 control 0.5364 ± 0.0008 vs mix 0.5374 ± 0.0042; unseen 0.7077 vs 0.7053). d192/enc4 (3.08 M) single seed: +0.64 pp human top-1 at `extra_w 0.3` — *suggestive, not significant* (seed sd ≈ 0.4 pp). **Production weights unchanged.** Next if continued: 3-seed d192 study; scale the *typist simulator* on real Devanagari news text (IRIIS ≈ 10 GB) instead of 32 k Wikipedia articles; keep all human sets eval-only.
* Planned link to ASR: (1) round-trip test Shrota-romanizer → TLM → Devanagari; (2) use TLM as a spelling-normaliser for user-typed queries / hot-words in the ASR decoder; (3) evaluate Shrota's Romanized output against human-typed Roman (`04_…`).

## Gaps
No `transliterationlm-v2` HF repo exists yet (owner decision: publish to a **public** repo when ready); the Kotlin engine never compiled; the 80 KB `TRANSLITERATION_STATUS.md` and 68 KB `DATA_FACTORY_STATUS.md` session logs are not included (ask the owner if needed).
