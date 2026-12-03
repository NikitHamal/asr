# 06 · Prioritised next steps (what to do with this pack)

Constraint reminder: you may have **no GPU and no internet**. Part A is doable offline with the files here; Part B needs a GPU box + data downloads
(hand it to the owner as a ready-to-run plan); Part C lists decisions that need the owner.

## A. Offline / CPU-only work (high value, low risk)
1. **Verify the pack.** Run `offline_demo/shrota_onnx_demo.py` on the 12 sample clips (`shrota-v3-base-kd-int8-*.zip`) and diff against
   `evidence/demo_output_12_samples_standard.txt`. Run `tests/test_dual_script.py`, `tests/test_norm_tokenizer.py` (needs `pytest`, `numpy`, `torch` for some). Report any failure first.
2. **Audit the evaluation harness** (`shrota3/text.py`, `metrics.py`, `scripts/eval_v3.py`, `scripts/bench_fair_v3.py`) for bugs/unfairness; independently re-derive
   the WER definition; check the 12 samples' refs/hyps by hand. Specifically explain the **CER anomaly** (SLR54 CER ≈ 22–25 % at WER ≈ 35–37 %, vs FLEURS CER 14 % at WER 37 %): look at per-utterance
   alignments for the shipped model on `samples.json` and at SLR54 reference noise; propose a fixed-reference or "lenient-reference" evaluation.
3. **Fuzzy leakage audit** design: char-n-gram/MinHash near-duplicate detection of train vs dev/test sentences (SLR54 sentence reuse is massive), speaker-ID proxies. Write the script (`scripts/audit_near_dups.py`) so the owner can run it where data exists; define a pass/fail threshold.
4. **Romanizer improvements** (`shrota3/romanize.py` + JS port, keep both in lock-step + parity vectors): clean-up pass for stray viramas, evaluate rules against human-typed Roman data from TransliterationLM
   (`../transliterationlm/`; you will need to ask the owner for `data/gold/*.tsv.gz` or use the Byakaran/Aksharantar test tables if included), add an n-best/variant output. Add tests.
5. **Decoder work (pure Python/JS, testable on logits):** the beam search + word 3-gram gives −2…−6 WER. Candidates: (a) word-level hot-word/lexicon bonus; (b) better LM smoothing (Kneser–Ney) and a *larger but still compact* LM (current: 29 MB gz is already bigger than the model);
   (c) LM-free n-best rescoring with a tiny char LM; (d) CTC-level post-processing (collapse doubled virama, drop word-initial matras). Evaluate **only on dev** logits, then once on test. You need logits: dump with the demo script on whatever audio the owner provides (the 12 samples are too few).
6. **Production hardening (code review):** `asr` site JS (`js/engine.js` segmenting at 22 s, memory use of the 29 MB gz LM decompression via `DecompressionStream`, error paths), Kotlin `android/ShrotaStreamingEngine.kt` (v2 only, never compiled), streaming for v3 (design an ONNX with explicit cache I/O or chunked re-encode with look-ahead; the PyTorch model already supports `chunk=`).
7. **Make the box scripts portable:** `scripts/box/*` hard-code `/work/...`, MoLab and `/tmp` token files. Refactor into a single config-driven runner (env var `WORK`), add `--dry-run` that validates paths without a GPU, so the next GPU session starts in minutes instead of debugging.
8. **Docs/reproducibility:** a one-file `REPRODUCE.md` with exact data URLs/versions, expected clip counts and hashes (`reports/data_audit.json`), a requirements.txt (not present in the repo — derive from imports: torch, torchaudio?, transformers, sentencepiece, onnx, onnxruntime, soundfile, numpy, huggingface_hub, datasets/webdataset as used).

## B. GPU plan (to hand to the owner / next GPU box) — in strict order, each gated
0. `bash scripts/box/bootstrap_fresh.sh` equivalent (see `plan/SPRINT_STATUS_8.md`): clone, `pip` deps, pull checkpoints from public HF `NikitHamal/shrota-v3` + `shrota-pro-ckpt`, rebuild the 105.6 h clean cache with `prefetch_data.py → build_shards.py → prep_features.py`; **confirm all 5 leak gates = 0 and train/dev/test counts match `reports/data_audit.json`** before anything else.
   Keep rolling top-K checkpoints on the box *and* sync to a **public** HF repo (private quota is full; never delete unrelated HF repos).
1. **Cheapest win first:** evaluate `iv_base` (`shrota-v3/iv_base/best.pt`; fine-tuned base_kd on IndicVoices) on frozen `test_slr54/test_fleurs/test_cv17/test_iv`, greedy and with LM (LM tuned on dev). Its dev_fleurs is 3 WER better than base_kd. If it beats the shipped metric by the `gate.py` margin (≥ 0.3 mean WER), export int8 and ship.
2. Finish teacher stage 3 (`t24b`, resumable from HF `shrota-pro-ckpt/t24b/last.pt`, ≈ 1.3 k steps left), longer low-LR tail; evaluate with/without LM. Teacher is the ceiling and the KD source.
3. KD for the edge model **with IndicVoices audio included**: currently teacher targets exist only for the clean 105.6 h (`extract_teacher_feats.py` ran on clean train). Extract targets for IV clips too (train splits only), so base_kd-style distillation sees the diverse audio instead of CTC-only (`kd_partial`).
4. 16-layer pruned-teacher "Pro" tier (`scripts/w2v_tools.py prune|export`), int8 ONNX < ~150 MB, JS fbank already written (`web_frontend_pro/js/fbank_w2v.js`). Ship as an optional tier only if the gate is met.
5. Ablations (one change at a time, ≥ 2 seeds if effect < 1 WER): speed perturb + noise/RIR on IV audio; SpecAugment strength; LM α/β/beam (dev only); tokenizer 512 vs 1024; model depth 12 vs 16 at d256.
6. **Only after beating the clean baseline:** training-only ablation with high-confidence teacher/agreement-filtered conversational audio (private mined set). Keep iff it lowers WER on clean held-out *unseen* audio; never put it in dev/test; report both numbers.
7. Dual-script: evaluate Romanized output against human Roman references (see §A4) and decide default style; wire the TLM round-trip as an automatic regression test.

## C. Needs the owner
* GPU box availability/budget; where to host checkpoints publicly (HF public repos `NikitHamal/shrota-v3`, `shrota-pro-ckpt` already exist; `NikitHamal/transliterationlm-v2` does **not** exist yet).
* Whether the private mined audio may be used for the training-only ablation and under what licence/consent.
* GitHub Pages for the `asr` repo (needs paid plan for private; it is **public now**, so Pages should be enableable — the workflow `.github/workflows/pages.yml` mentioned in sprint 5 is not in the current repo).
* Whether to publish the TransliterationLM code (private repo; only its docs/benchmark tables are in this pack).

## D. Pitfalls that already cost time
* Never compare numbers across different splits/normalisers; the v2 README table is retracted.
* CV17 test is only 283 clips: differences < 3 WER are noise there. FLEURS test has 343 unique sentences. SLR54 test has 20 speakers.
* `nonblank_rate` ≈ 0.14–0.22 is normal; ≈ 0.5 (char model) or ≈ 0 means collapse/wrong tokenizer.
* INT8 export changes log-probs noticeably (max |Δ| ≈ 1–1.8) even though argmax agrees on the probe batch → always re-measure WER on int8 (not done yet).
* ORT-Web in a browser can't use threads on GitHub Pages (no COOP/COEP) → 1 WASM thread only.
* Don't run long CPU jobs on notebook kernels; GPU boxes get reaped without warning → sync checkpoints every ≤ 10 min to public HF.
