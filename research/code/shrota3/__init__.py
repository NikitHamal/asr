"""Shrota v3 — GPU-ready, leak-free, offline-first (+dynamic-chunk streaming) Nepali ASR.

Modules
    text       Nepali normaliser + orthography-lenient key (hraswa/dirgha, chandrabindu)
    metrics    exact WER / CER (strict and lenient)
    tokenizer  SentencePiece-unigram wrapper, blank == id 0
    model      Conformer-CTC with RoPE, dynamic-chunk masks, self-conditioned InterCTC
    data       sharded int16 waveform store, bucket sampler, waveform augmentation, SpecAugment
    decode     greedy + CTC prefix beam search with word n-gram LM fusion
    train      resumable trainer (EMA, bf16, SIGTERM-safe checkpoints, HF Hub sync)
    export     ONNX (opset 17, MatMul-only INT8) + parity / latency benchmark
"""
__version__ = "3.0.0"
