# Frozen-test summary (offline greedy CTC, strict WER/CER %, no LM)

Splits are speaker- **and** sentence-disjoint from training; `reports/data_audit.json` reports **all 5 leak checks = 0**
(146,328 clips / 105.6 h train cache). Raw per-run JSON lives on the GPU box (`/work/Shrota/reports/test_results_*.json`).

| model | params | SLR54 WER / CER | FLEURS WER / CER | CV17 WER / CER | 320 ms streaming WER (SLR54 / FLEURS / CV17) |
|---|---|---|---|---|---|
| tiny (CTC, step 34 k) | 5.1 M | 41.37 / 25.27 | 46.19 / 18.67 | 56.63 / 19.67 | 46.28 / 50.73 / 57.32 |
| **tiny_kd** (w2v-BERT-2.0 KD, step 57 k) | 5.1 M | **39.98 / 24.44** | **43.27 / 17.10** | **53.25 / 17.59** | 45.37 / 49.93 / 56.20 |
| base (CTC, step 13.4 k, early snapshot) | 18.8 M | 40.38 / 24.83 | 44.02 / 17.06 | 53.76 / 18.20 | 45.49 / 49.10 / 55.88 |
| base_kd | 18.8 M | *in training (step ~10 k / 36 k) — no test number yet, do not quote one* | | | |

Baselines (same frozen sets, shared normaliser): MMS-1b-all 73.2 / 31.3 / 52.8 WER; whisper-large-v3 98.0 / 89.8 / 81.4; whisper-small 150.5 / 121.2 / 113.9.

Export (tiny_kd): 6.61 MB INT8 / 20.64 MB FP32, RTF 0.0018 (INT8, 1 thread), no `ConvInteger`.
FP32 ONNX max |Δ| raw log-prob 3.4e-5 (strict 1e-5 gate **not** met; argmax agreement 100 %). INT8 raw max |Δ| 1.8 (argmax agree 100 %); INT8 frozen-test WER equality is **not yet measured**.

Honest standing: tiny_kd beats MMS-1b in-domain (SLR54) and is ~12 WER behind on FLEURS and tied on CV17 — KD gave ≈ 1.4 / 2.9 / 3.4 WER over the CTC-only tiny.
