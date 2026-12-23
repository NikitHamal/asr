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
- **WASM SIMD128 runtime**: `wasm/shrota_wasm.{js,wasm}` (272 KB total, ~55× smaller than ORT Web).
- **Web/Worker integration**: `js/gguf_session.js`, `js/engine.js` (`preferGguf = true`), `js/asr-worker.js` (GGUF-first with automatic ONNX fallback), updated `model_{swara,tiny_v8,tiny_v85}/meta.json`.
- **Parity verified** (`Shrota/scripts/verify_shrota_gguf_parity.py`): `failures=0`, 3-model mean CER `11.609%` vs ORT `11.785%` (−0.176%), 1.44×–1.62× faster 1T streaming, 3.5× less RAM (`52 MB` vs `186.7 MB`).
- **New tests**: `tests/gguf.test.mjs` — **4/4 subtests PASS**.

## 3. Left To Do
1. **Upload Shrota GGUF v3 weights to Hugging Face** (`model.q8_0.gguf`, `aed.q8_0.gguf` for Swara, updated `meta.json`, updated `SHA256SUMS.txt`):
   - `NikitHamal/shrota-swara`
   - `NikitHamal/shrota-tiny-v9`
   - `NikitHamal/shrota-tiny-v8.5`
2. **Fix 5 pre-existing test errors in this repo**:
   - `tests/app.test.mjs` lines 115 & 148: update expected default model from `"model_tiny_v8"` to `"model_swara"`.
   - `tests/ctc.test.mjs` line 198: align `-Infinity` frame handling between `js/ctc.js` and `baselineBeamSearch` (`ctc.test.mjs:35`). If `js/ctc.js` is edited, re-sync to `Shrota/web_frontend_pro/js/` with `Shrota/scripts/sync_asr_js.py`.
   - `tests/streaming.test.mjs`: set `ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;` after importing `asr-worker.js` (fixes Node 22 `ERR_UNSUPPORTED_ESM_URL_SCHEME`; do not alter `js/asr-worker.js:11`).
   - `tests/lazy_cache_stitch.test.mjs`: import `* as ort from "../vendor/ort.wasm.min.mjs"` and set `ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;` after importing `asr-worker.js`.
   - `tests/test_publish_benchmarks.py`: add `shrota_swara` to `data/benchmark_source.json` and `tools/publish_benchmarks.py` so `publish_benchmarks.py --check` passes without dropping `shrota_swara` from `benchmarks.json`.
3. **Re-run all checks**: 13/13 `tests/*.mjs`, `python3 tests/test_publish_benchmarks.py`, and `Shrota/scripts/audit_shared_js.py --require-peer`.
4. **Next phases**: Phase 3 (**TransliterationLM**) and Phase 4 (**Glyph OCR**).

Full details: see `Shrota/HANDOFF_GGUF.md`.
