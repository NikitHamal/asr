# Shrota v3 — architecture, data, training and gates (GPU-ready plan)

## 1. Targets (all on frozen, leak-free test sets; strict WER is the headline)

| Model | Params | INT8 ONNX | 1-thread CPU RTF | Role | Gate to ship |
|---|---:|---:|---:|---|---|
| **Shrota-Tiny v3** | 5.10 M | 6.6 MB (measured) | 0.0018 (measured, fp32 0.0026) | browser/Android | test_slr54 WER ≤ 12 %, test_fleurs ≤ 32 % |
| **Shrota-Small v3** | 10.67 M | ≈ 11 MB | ≈ 0.004 | mid phones | test_fleurs ≤ 26 % |
| **Shrota-Base v3** | 18.81 M | ≈ 19 MB | ≈ 0.008 | flagship edge | test_slr54 ≤ 8 %, test_fleurs ≤ 22 % |
| **Shrota-Large v3** | 98.5 M | server | — | from-scratch server model / teacher ensemble member | test_fleurs ≤ 20 % |
| **Teacher** w2v-BERT 2.0 CTC | 600 M | — | — | ceiling + pseudo-labels | test_fleurs ≤ 15 % (engineering target, to be measured) |

*Gates are engineering targets derived from the measured baselines (existing v2 Base: 51.9 % FLEURS; MMS-1b-all: 31.3 % FLEURS) and from published
conformer-100h / w2v-BERT numbers — they are **not** claims. The run reports whatever it gets; promotion is automatic only if the gate is met.*

## 2. Data (`scripts/prefetch_data.py` → `build_shards.py` → `prep_features.py`; all done on CPU, cached, ~3 min to rebuild)
* Train: SLR54-cleaned (146,478 clips, 105.6 h after leak/quality filters) + FLEURS train (3,332 clips, ~10 h) + (Stage C) teacher-verified extra audio.
* Dev: `dev_slr54` (1,000, 11 spk), `dev_fleurs` (305). Test (frozen): `test_slr54` (2,000 unique sentences, 20 unseen spk), `test_fleurs` (726), `test_cv17` (283).
* Gates: speaker overlap 0, sentence overlap 0 (train vs every dev/test), enforced in `data_audit.json` and `gpu_preflight.py`.
* Text normalisation: `shrota3/text.py` (NFC, no ZWJ/ZWNJ, no punctuation/danda, digits → Devanagari, Latin lower-case). Lenient key folds ी/ि, ू/ु, ँ/ं, ङ/ञ→न, ष→श for the secondary metric.
* **Private mined conversational/Vedic data is excluded** until Stage C (its references are agreement-filtered pseudo-labels).
* Text for the LM: train transcripts + `IRIIS-RESEARCH/Nepali-Text-Corpus` (news, ~10 GB) / `Sakonii/nepalitext-language-model-dataset`, sentence-exact decontaminated against all dev/test (`scripts/build_lm.py`).

## 4. Tokenizer
SentencePiece unigram, 512 pieces, `<blank>` = id 0, identity normalisation (we normalise ourselves). Measured 3.94 tokens/s, 7.28 frames/token at 25 Hz, 0.0 % CTC-infeasible.

## 5. Model (`shrota3/model.py`)
80-mel/25 ms/10 ms log-mel + global CMVN (same front-end as the shipped browser/Android code) → 2× Conv1d(k3,s2) subsampling (40 ms) →
N × Conformer block (macaron FFN, **RoPE** MHSA via SDPA, GLU + causal depthwise conv k=15, LayerNorm instead of BatchNorm) → linear CTC head.
* **Dynamic-chunk training**: per batch chunk ∈ {full 50 %, 4 fr = 160 ms 15 %, 8 fr = 320 ms 20 %, 16 fr = 640 ms 15 %}, unlimited left context. Same weights decode offline or streaming.
* **Self-conditioned InterCTC** (shared head, layers n/3 and 2n/3, weight 0.3): `x += W·softmax(head(x))`.
* Loss = per-token-normalised CTC (`reduction='sum'`/total tokens), bf16 autocast, logits cast to fp32 for CTC.
* Presets: tiny d144×10, small d192×12, base d256×12 (ff 1024), large d512×16 (8 heads, ff 2048).
* Export: opset 17, manual attention (no SDPA op), **INT8 on MatMul only** → zero `ConvInteger`, runs on onnxruntime-web / XNNPACK / NNAPI.

## 6. Training recipe (exact)
AdamW β=(0.9,0.98), wd 1e-3 (no decay on norms/bias), peak lr tiny 2e-3 / small 1.8e-3 / base 1.5e-3 / large 8e-4, linear warm-up 4–6 k steps then cosine → 1e-5 at 150 k steps,
grad-clip 1.0, EMA 0.999 (0.9995 large), batches ≈ 1,200–2,400 padded-seconds (bucketed), per-utterance SpecAugment (2 freq masks ≤ 27 bins, ~1 time mask / 100 frames ≤ 5 % of length, cap 40), speed 0.9/1.0/1.1, gain ±6 dB, white noise (p 0.3, SNR 15–35), babble (p 0.15, SNR 10–25). Dev eval every 3 k steps (offline + 320 ms streaming); `best.pt` by mean dev WER.
GPU cost is an *estimate to be replaced by `gpu_preflight.py`'s measured audio-h/wall-h*: 150 k steps × ~1,600 s of audio ≈ 67 k audio-hours ≈ 640 epochs-equivalent of the 105 h train set if the schedule is run to the end — in practice stop at the dev-WER plateau (expect 20–40 k steps); Teacher 12 k steps ≈ a few hours.

## 7. Stages
* **Stage 0 — done on CPU**: data cache + audit, tokenizer, CMVN, unit tests, real-audio overfit, CPU mini-run, ONNX/INT8 parity + RTF.
* **Stage A — teacher** `scripts/teacher_w2vbert_ctc.py train` (CPU-smoke-tested): char-CTC fine-tune of `facebook/w2v-bert-2.0` (+adapter), lr 5e-5, 12 k steps.
* **Stage B — from-scratch students** `scripts/gpu_launch.sh base|tiny|small|large` — tells us honestly how far data alone goes; ablations: vocab 256/512/1024, chunk probs, InterCTC on/off.
* **Stage C — teacher-assisted data**: transcribe the private mined audio (+ any unlabeled Nepali speech) with the teacher; keep utterances where teacher beam-LM hypothesis and a second system (MMS-1b `npi`) agree (char-level agreement ≥ 0.9 and teacher posterior confidence ≥ τ); retrain students on train ∪ pseudo-verified; **tests untouched**.
* **Stage D — decode + polish**: word 3-gram LM shallow fusion (`beam_search`, α∈[0.3,0.8], β∈[0,2] tuned on dev only), then optional Shuddha spelling refiner reported *separately*.
* **Stage E — edge export**: `python -m shrota3.export` → `docs/models/`, streaming JS/Kotlin port consumes chunked logits (same 80-mel front-end), update Studio metrics from `reports/*.json` automatically.

## 8. Evaluation protocol (`scripts/eval_v3.py`)
Per split: strict WER, CER, lenient WER, sentence-exact; offline vs 320 ms streaming; greedy vs beam+LM; encoder RTF; 15 worst utterances for error analysis. Always report with the split name and decoder. Baselines (MMS-1b-all, Whisper) must be run through the same `shrota3.metrics.score` with the same normaliser and forced Nepali.

## 9. Exact GPU commands
```bash
git clone … && cd Shrota                       # on the fresh GPU box; put the HF token in /tmp/hf_token
bash scripts/gpu_launch.sh base                # data cache (3 min) → tests → preflight → train (resumes automatically)
bash scripts/gpu_launch.sh teacher             # in a second tmux pane / after base
python scripts/eval_v3.py --ckpt /work/runs/base/best.pt --lm /work/shrota3/cache/lm3.gz --out reports/base_eval.json
python -m shrota3.export --ckpt /work/runs/base/best.pt --out export/base
```
