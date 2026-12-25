# Shrota (श्रोता)

Nepali speech recognition that runs entirely in your browser. Record from your microphone or drop an audio file to get simultaneous **Devanagari** and **Romanized Nepali** output. Nothing is uploaded — your voice never leaves your device.

**Live Demo:** https://nikithamal.github.io/asr/  
**Model Downloads:** [GitHub Releases (`v9.0.0`)](https://github.com/NikitHamal/asr/releases/tag/v9.0.0)

## Models

Both browser models are 27.7M-parameter, 14-layer streaming Conformer-CTC acoustic engines quantized to **INT8 ONNX** (~31.1 MB) and run via ONNX Runtime Web (WASM) in a dedicated Web Worker:

| Model | Offline ONNX | Streaming ONNX (320 ms) | Decoder |
|---|---:|---:|---|
| **Shrota Tiny v9** *(default)* | 31.1 MB | 31.0 MB | Greedy CTC or 16-beam prefix search + optional 27 MB local 3-gram LM |
| **Shrota Tiny v8.5** | 31.1 MB | 31.0 MB | Greedy CTC or 16-beam prefix search + optional 27 MB local 3-gram LM |

Switch between **Tiny v9** and **Tiny v8.5** directly in the web app, or download standalone ONNX weights, tokenizers, CMVN stats, and the shared 3-gram language model from [Releases](https://github.com/NikitHamal/asr/releases/tag/v9.0.0).

## Benchmarks

Strict normalized word error rate (**WER %**, lower is better) on the same frozen test clips, with the same text normalizer for every system. Decoders and sources are in [`benchmarks.json`](benchmarks.json).

Models of about 40 MB or less:

| System | Size | OpenSLR54 | FLEURS | Common Voice 17 | IndicVoices (text-disjoint) | IndicVoices (official valid) |
|---|---:|---:|---:|---:|---:|---:|
| **Shrota Swara** | 31.1 MB int8 | 18.7 | 31.4 | 30.5 | 34.6 | 33.4 |
| **Shrota Tiny v9** | 31.1 MB int8 | 19.9 | 32.0 | 32.7 | 34.8 | 34.5 |
| Shruti Nepali · Udgam Labs | 29.7 MB | 43.0 | 42.6 | 50.3 | 43.0 | 43.7 |
| Ratna · Ampixa Labs | 35.1 MB int8 | 40.8 | 56.5 | 47.5 | 58.2 | 58.9 |

Larger models:

| System | Size | OpenSLR54 | FLEURS | Common Voice 17 | IndicVoices (text-disjoint) | IndicVoices (official valid) |
|---|---:|---:|---:|---:|---:|---:|
| **Shrota Large (research)** | 115M params | 11.9 | 20.6 | 24.8 | 30.5 | 29.1 |
| IndicConformer Nepali · AI4Bharat | 137.7 MB int8 | 15.3 | 29.0 | 30.2 | 34.8 | 34.8 |
| OmniASR CTC 1B · Meta | 1B params | 64.8 | 31.3 | 37.9 | 68.0 | 66.7 |
| MMS-1b-all · Meta | 1B params | 55.9 | 31.2 | 53.0 | 69.1 | 71.1 |
| Wav2Vec2 · Anish Shilpakar | 315M params | 33.7 | 47.5 | 58.8 | 79.5 | 84.2 |
| OmniASR CTC 300M · Meta | 326M params | 74.1 | 44.0 | 56.0 | 76.2 | 77.2 |
| Wav2Vec2 · gagan3012 | 315M params | 71.2 | 65.9 | 76.3 | 89.1 | 90.9 |
| Whisper large-v3 · OpenAI | 1.55B params | — | 89.8 | 81.4 | — | — |

Shrota Swara and Tiny v9 are measured on the shipped INT8 ONNX files. Shrota Large is a research model and is not released. Other systems run as their authors publish them, some without a language model.

## Run Locally

```bash
python3 tools/serve.py
# open http://127.0.0.1:8000
```

The local server enables cross-origin isolation so ONNX Runtime can use up to four WASM threads. Hosts without isolation, including GitHub Pages, use one thread. Microphone access requires HTTPS or a loopback address.

With live captions off, the worker starts processing completed segments while you record. For recordings longer than 22 seconds, this reduces the wait after Stop. The reported compute time includes that background work.

## Tests

```bash
npm test
python3 tools/publish_benchmarks.py --source data/benchmark_source.json --repo-dir . --check
python3 -m unittest discover -s tests
```

## Layout

| Path | Purpose |
|---|---|
| `index.html`, `css/`, `js/app.js` | Web app UI and model selector |
| `js/asr-worker.js`, `js/engine.js`, `js/pcm-worklet.js` | Off-main-thread ONNX WASM inference, 320 ms streaming, and audio capture |
| `js/ctc.js`, `js/lm.js`, `js/features.js`, `js/boundary.js`, `js/romanize.js` | Prefix beam decoder, 3-gram LM, log-mel features, boundary rules, and romanization |
| `model_tiny_v8/`, `model_tiny_v85/` | Shipped INT8 ONNX models (Tiny v9 & Tiny v8.5), tokenizers, CMVN, and shared 3-gram LM |
| `samples/`, `benchmarks.json`, `tiers.json` | Held-out demo clips and schema-validated benchmark/model manifests |
## License

Code is MIT (see [LICENSE](LICENSE)). Model weights and language model assets are [CC BY 4.0](LICENSE-MODELS.md): use, share, convert and fine-tune them, including commercially, as long as you credit Shrota by Nikit Hamal and say what you changed.
