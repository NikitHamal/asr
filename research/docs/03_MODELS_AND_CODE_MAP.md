# 03 · Models, architecture and code map

Everything below is under `research/code/` (a copy of the private `Shrota` repo at commit `028a281`, plus `offline_demo/`).

## 1. Shipped model contract (Shrota-Base v3 KD, int8 ONNX)
* **Input** `feats` float32 `[1, T, 80]`: 16 kHz mono → causal-padded (240 zero samples) periodic-Hann 400-sample window, hop 160, 80 Slaney-area-normalised mel triangles (20–7600 Hz),
  `log(max(mel,1e-10))`, **global CMVN** `(x-mean)/max(std,1e-5)` from `cmvn.json` (`mean[80]`, `std[80]`). Exactly `floor(n/160)` frames. (Same maths in `shrota/features.py`, `asr/js/features.js`, `offline_demo/shrota_onnx_demo.py`.)
* **Output** `logp` float32 `[1, ⌈T/4⌉, 512]` CTC log-probs at **40 ms/frame**; id 0 = `<blank>`, id 1 = `<unk>`; pieces in `tokenizer.json` (`pieces`, `blank`), SentencePiece unigram 512 with `▁` word marker.
* Full-context (offline) ONNX; max ≈ 22 s per call in the site (longer audio is split at the quietest point). The same weights also support **dynamic-chunk streaming** in PyTorch (`chunk=4/8/16` frames = 160/320/640 ms; WER cost ≈ +3–5 abs at 320 ms, see `01_…`). A streaming *ONNX* for v3 does **not** exist yet (the v2 streaming ONNX family does, legacy).
* INT8 = MatMul-only dynamic quantisation (no `ConvInteger`; runs on ORT-Web WASM / XNNPACK / NNAPI). Native 1-thread RTF 0.0042 (base int8), 0.0018 (tiny int8); browser WASM 1 thread ≈ RTF 0.05 (sprint 5 measurement; **no real-browser run was ever done in the sandbox**).
* Decoding options: greedy, or CTC prefix beam search (beam 16, `topk 12`, prune −12) with a **pruned interpolated absolute-discount word 3-gram** (`lm.json.gz`: 813,812 words, N=34.9 M tokens, D=0.75, CSR layout; `α=0.15, β=2.0` chosen on dev). Python: `shrota3/decode.py`, `scripts/web_release.py::PrunedLM`; JS: `asr/js/ctc.js`, `lm.js`.

## 2. Architecture v3 (`shrota3/model.py`)
80-mel front-end → 2×Conv1d(k3, s2) subsampling (→ 40 ms) → N × Conformer (macaron FFN, **RoPE** MHSA, GLU + causal depthwise conv k=15, LayerNorm not BatchNorm) → linear CTC head (512).
* **Dynamic-chunk training**: per batch chunk ∈ {full 50 %, 4 fr 15 %, 8 fr 20 %, 16 fr 15 %} so one model does offline and streaming.
* **Self-conditioned InterCTC** at layers n/3 and 2n/3 (shared head, weight 0.3).
* Loss: CTC normalised per target token; bf16 autocast, CTC in fp32. AdamW β(0.9, 0.98), EMA 0.999, SpecAugment per utterance, speed 0.9/1/1.1, gain, white/babble noise.
* **Knowledge distillation** (`shrota3/kd.py`, `scripts/extract_teacher_feats.py`): the teacher is run **once, offline, on the clean *train* split only** and stores per clip its last adapter hidden states (n×1024, fp16) and **character-level** CTC log-posteriors (n×Vc). The student (any tokenizer/depth) learns through two *training-only* heads (never exported): `L_h = 1 − cos(W_h·h_student, h_teacher)` (weight `kd_w_h 0.5`) and `L_lp = T²·KL(softmax(teacher_logp/T) ‖ softmax(W_c·h_student/T))`, T=2 (weight `kd_w_lp 0.2`). Teacher frames are nearest-neighbour-resampled to the student's output length, so speed perturbation stays aligned; augmentation hits only the student input (noisy-student style). `kd_partial` masks KD per sample when a clip has no teacher targets (IndicVoices gold audio → CTC only). dev/test audio is never used.
* Presets: tiny d144×10 (5.1 M), small d192×12 (10.7 M), base d256×12 ff1024 (18.8 M), large d512×16 (98.5 M).
* Teacher: `facebook/w2v-bert-2.0` + CTC head (`scripts/teacher_w2vbert_ctc.py`), 24 layers (580 M), **character-level** CTC head (so teacher WER is char-CTC greedy; the 512-piece Shrota tokenizer is the students' only); GPU re-implementation of its SeamlessM4T fbank in `shrota3/w2v_fbank.py` (55× faster than the HF CPU extractor).
* Pro-student path: `scripts/w2v_tools.py {prune,export,fbank}` (layer-prune a 24-layer teacher to 16/8 layers, int8 ONNX export with conv→Linear surgery, fbank params), `scripts/pro_eval.py`, `web_frontend_pro/` (browser tier switch + w2v fbank in JS, `fbank_parity_test.mjs`). Exercised in smoke logs only — see `09_…`.

## 3. Directory map
| path | what |
|---|---|
| `shrota3/` | **v3 core**: `model.py`, `train.py` (resumable, SIGTERM-safe, HF sync, `init_ckpt`, `kd_partial`), `data.py` (int16 shard store, bucket sampler, augment), `kd.py`, `decode.py` (greedy + prefix beam + NgramLM), `export.py` (ONNX opset 17 + parity/latency), `infer.py` (`ShrotaASR`, dual script, streaming events), `romanize.py`, `text.py`, `metrics.py`, `tokenizer.py`, `w2v_fbank.py` |
| `shrota/` | **v1/v2 legacy** (causal FastConformer + TDT/CTC, 4-gram LM, Shuddha refiner, streaming ONNX): `conformer.py`, `tdt_ctc.py`, `lm_beam.py`, `shuddha.py`, `streaming.py`, `export_onnx.py`, `features.py` (the front-end still used by v3), `norm.py`, `tokenizer.py` |
| `configs/` | JSON run configs: `tiny`, `small`, `base`, `large`, `tiny_kd`, `base_kd`, `base256_kd`, `wide_kd`, `char_base_kd`, `iv_base` |
| `scripts/` | data: `prefetch_data.py`, `build_shards.py`, `prep_features.py`, `prepare_indicvoices.py`, `merge_corpus.py`, `build_lm.py`/`build_nepali_lm.py`; train/eval: `gpu_launch.sh`, `gpu_preflight.py`, `eval_v3.py`, `bench_baselines.py`, `bench_fair_v3.py`, `teacher_w2vbert_ctc.py`, `extract_teacher_feats.py`, `tune_lm.py`, `w2v_tools.py`, `pro_eval.py`; release: `web_release.py`, `ship_asr.py`, `final_eval_export.py`; legacy v1/v2 builders (`train_base_v2.py`, `forensic_audit_v1.py`, …) |
| `scripts/box/` | unattended GPU-box machinery: `bootstrap_fresh.sh`, `supervisor.sh`, `pipeline.sh` (idempotent stage machine), `ckpt_sync.py` (HF sync), `pdl.py` (resumable parallel downloader), `iv3_prep.*`, `gate.py` (ship gate), `ship_site.sh` — **hard-coded `/work/...` paths and MoLab assumptions**; treat as reference, not as portable tooling |
| `tests/` | `test_v3.py`, `test_kd.py`, `test_dual_script.py`, legacy `test_norm_tokenizer.py`, `test_streaming_onnx.py` (reported 15/15 on CPU at sprint 3 time; **not re-run in this pack**) |
| `monitor/` | Marimo dashboard cards for the GPU box (not needed offline) |
| `web_frontend_pro/` | browser frontend with Fast/Pro tiers (the public `asr` repo root is the *Fast-only* build of this) |
| `android/` | Kotlin streaming engine for the **v2** ONNX (never compiled in the sandbox) |
| `offline_demo/` | **new**: torch-free demo `shrota_onnx_demo.py` (numpy + onnxruntime) verified against the shipped model on the 12 sample clips (`evidence/demo_output_12_samples_standard.txt`) |

## 4. Legacy v2 family (kept for streaming/Android; numbers retracted)
Base v2 (13.42 M, causal 12L FastConformer d256, 4× subsampling, SC-InterCTC at 4/8, hybrid stateless TDT+CTC, 13.82 MB int8 enc+dec, 160 ms chunks, RTF 0.0165), Tiny v2 (3.08 M, 3.5 MB), Shuddha v2 (1.59 M edit-constrained Transformer for hraswa/dirgha + punctuation, 1.8 MB), 4-gram subword LM (2.07 MB). Their published WERs came from non-sentence-disjoint splits and pseudo-labelled "gold"; the Shuddha "29.8→11.1 %" figure is on *synthetically corrupted* text, not ASR output. Use the models only as engineering references (cache-aware streaming ONNX, Kotlin engine), not as accuracy claims.

## 5. Minimal recipes
```bash
# offline inference, no torch, any machine with python3 + numpy + onnxruntime
python3 research/code/offline_demo/shrota_onnx_demo.py --model model.int8.onnx --tokenizer tokenizer.json --cmvn cmvn.json --wav clip.wav --style casual
# train (needs GPU + rebuilt caches; see 05/06 and plan/GPU_RUNBOOK.md)
bash scripts/gpu_launch.sh base            # CTC-only base;  configs/base_kd.json for KD (needs extract_teacher_feats.py output)
python scripts/eval_v3.py ...              # frozen-test evaluation (see script header)
```
