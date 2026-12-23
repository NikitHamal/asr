# Shrota model license: CC BY 4.0

Copyright (c) 2026 Nikit Hamal

The Shrota model files are licensed under the **Creative Commons Attribution 4.0 International License** (CC BY 4.0).

- Summary: https://creativecommons.org/licenses/by/4.0/
- Full license: https://creativecommons.org/licenses/by/4.0/legalcode

The full license is what applies. The notes below only explain it.

## What it covers

**Shrota Swara** (including its rescorer), **Shrota Tiny v9**, **Shrota Tiny v8.5** and the **Shrota Nepali 3-gram LM**, in every format they are published in: ONNX, GGUF, the language model files, and the tokenizer, CMVN and metadata files that ship with them.

The Shrota source code is licensed separately under the MIT License: https://github.com/NikitHamal/asr/blob/main/LICENSE

## What you can do

Use, share, convert, quantize, fine-tune and build on the models, including commercially. You can publish the result.

## What you need to do

- **Give credit** to Nikit Hamal and link to https://github.com/NikitHamal/asr and to the license.
- **Say if you changed the files**, for example "quantized to INT4" or "fine-tuned on medical speech".
- **Don't imply** that Shrota or Nikit Hamal endorses you or your product.

An about page or credits screen is a good place for this. Example:

> Powered by Shrota ASR by Nikit Hamal (https://github.com/NikitHamal/asr), licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: none.

## Earlier copies

The same files were first published under the Shrota Model License 1.0. You may use those copies under CC BY 4.0 instead.

## Training data

The acoustic models were trained on these public datasets:

| Dataset | License |
|---|---|
| [OpenSLR 54](https://www.openslr.org/54/) (Nepali ASR training data, Google) | CC BY-SA 4.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) (Google) | CC BY 4.0 |
| [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (AI4Bharat) | CC BY 4.0 |

The datasets are not included in the model files and keep their own licenses.

## No warranty

The models are provided as is, without warranties, as set out in section 5 of the license. Transcription is not perfect, especially for names, technical terms, noisy audio and mixed-language speech. Have a person check the output before relying on it in medical, legal or emergency settings.

Questions: https://github.com/NikitHamal/asr/issues
