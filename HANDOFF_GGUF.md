# GGUF v3 & Low-Memory Runtime Handoff

## 1. Completed & Shipped Live (Phase 1 — Sakhiya Laya TTS)
- **`NikitHamal/tts`** pushed to `origin/main` (`3bc6f2b`).
- **`NikitHamal/Sakhiya`** pushed to `origin/main` (`d7d800d`).
- **Hugging Face uploaded & size-verified**: `sakhiya-laya`, `sakhiya-laya-en`, `sakhiya-2-lite`, `sakhiya-2-nano`, `sakhiya-2-femto`.

## 2. Built, Verified & Pushed Now (Phase 2 — Shrota ASR)
- **Unified GGUF v3 weights** (`shrota-conformer` + `shrota-aed`):
  - `model_swara/model.q8_0.gguf` (30,561,632 B, −50.8% vs offline+stream ONNX)
  - `model_swara/aed.q8_0.gguf` (4,799,776 B, −12.5% vs ONNX)
  - `model_tiny_v8/model.q8_0.gguf` (30,561,632 B)
  - `model_tiny_v85/model.q8_0.gguf` (30,561,632 B)
- **WASM SIMD128 runtime**: `wasm/shrota_wasm.{js,wasm}` (288 KB total, ~55× smaller than ORT Web).
- **Web/Worker integration**: `js/gguf_session.js`, `js/engine.js` (`preferGguf = true`), `js/asr-worker.js` (GGUF-first with automatic ONNX fallback), updated `model_{swara,tiny_v8,tiny_v85}/meta.json`.
- **New tests**: `tests/gguf.test.mjs` — **4/4 subtests PASS**.

### Accuracy (GGUF WASM vs ONNX Runtime Web, same FLEURS clips, features, decoder, LM and rescorer)
| Model | Clips | Greedy WER, GGUF / ORT | Beam WER, GGUF / ORT | Beam delta, 95% interval |
|---|---:|---:|---:|---:|
| `model_swara` | 726 | 33.50 / 33.51 | 31.43 / 31.43 | +0.01 (-0.17 to +0.19) |
| `model_tiny_v8` | 363 | 33.56 / 33.60 | 31.86 / 31.92 | -0.06 (-0.29 to +0.17) |
| `model_tiny_v85` | 363 | 34.29 / 34.39 | 33.15 / 33.19 | -0.04 (-0.27 to +0.18) |

CER intervals include zero everywhere too. Streaming (41 clips per model): greedy WER delta -0.27, 0.00, 0.00.

The 9 clips in `asr/samples/` are too few to compare WER: ORT's own result moves by 1 to 3 words out of 66 when its input changes by 1e-6 or the CPU changes. The earlier "tiny_v8 is 3 points worse" and "mean CER is better" readings were both that noise. `verify_shrota_gguf_parity.py` now measures ORT's range and gates on it. Its other gates (cosine >= 0.999, AED top-1 9/9, 1T == 4T) are unchanged.

### Speed (Swara, single thread, best of 7)
| | ORT Web | First GGUF WASM (`1559979`) | GGUF WASM now |
|---|---:|---:|---:|
| Offline, 3.3 s clip | 115 ms | 123 ms | 99 ms |
| Offline, 8.7 s clip | 301 ms | 382 ms | 284 ms |
| Offline, 21.9 s clip | 912 ms | 1313 ms | 871 ms |
| Streaming, per 320 ms chunk | 28.0 ms | | 14.0 ms |
| AED rescoring | 81 ms | 125 ms | 82 ms |

The first WASM build was slower than ORT Web for offline decoding, which is the site's default path. The rebuilt one is not, and its output is bit-identical to the first build.

**Native x86 is not a drop-in for ORT yet.** On an AVX512-VNNI machine the native engine streams 1.5x faster than ORT and peaks at 52 MB, but it takes 2.5x as long for offline decoding and 3.6x as long for AED (1T), because it has no VNNI kernel. The site is not affected.

### Test suite
13/13 `tests/*.mjs`, `tests/test_publish_benchmarks.py` and `audit_shared_js.py --require-peer` (0 diverged) pass. The 5 older failures were stale expectations or Node-only URL loading, and `js/` did not change. In `ctc.test.mjs` the bug was in the test's reference decoder, which dropped every beam after an all `-Infinity` frame.

### Re-running the checks
```bash
Shrota/scripts/build_shrota_wasm.sh                      # rebuild asr/wasm (Emscripten 3.1.6)
python3 Shrota/scripts/verify_shrota_gguf_parity.py      # 9 clips, about 30 s, needs build/shrota-cli
node Shrota/scripts/eval_gguf_fleurs.mjs --model model_swara --data <fleurs dir> --out swara_s0.jsonl
python3 Shrota/scripts/score_gguf_fleurs.py swara_s*.jsonl
```

## 3. Left To Do
1. **Put the new `wasm/` on `main`** before changing `meta.json` on Hugging Face. The older WASM there is accurate but slower than ORT for offline decoding.
2. **Hugging Face, weights first**: `model.q8_0.gguf` (plus `aed.q8_0.gguf` for Swara) and `SHA256SUMS.txt` to `shrota-swara`, `shrota-tiny-v9` (`model_tiny_v8`) and `shrota-tiny-v8.5` (`model_tiny_v85`). Nothing changes for visitors yet.
3. **Hugging Face, then `meta.json`**: this switches every visitor to the GGUF engine.
   - Do not copy `model_*/meta.json` over. Add the `gguf_*` / `aed_gguf*` keys to the copy already on Hugging Face.
   - Set `lm_url` to the absolute `https://huggingface.co/NikitHamal/<repo>/resolve/main/lm.bin.gz`. The worker resolves `lm_url` against the page, so the current `lm.bin.gz` value requests `nikithamal.github.io/asr/lm.bin.gz`, gets a 404, and beam mode has silently run as greedy since the 2026-12-22 move to Hugging Face weights.
   - Rehearsed in Chromium with these exact files: all 3 models load GGUF, LM and rescorer with no ONNX download and no console errors.
4. **Next phases**: Phase 3 (**TransliterationLM**) and Phase 4 (**Glyph OCR**), not started.

Converter and engine details: see `Shrota/HANDOFF_GGUF.md`.
