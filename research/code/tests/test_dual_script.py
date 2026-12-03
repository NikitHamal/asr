"""Dual-script (Devanagari + Romanized) tests: rules, numbers, conjuncts, loanwords, streaming, end-to-end API."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shrota3.romanize import Romanizer, StreamingRomanizer, romanize

S, C = Romanizer("standard"), Romanizer("casual")


@pytest.mark.parametrize("deva,std,cas", [
    ("नेपाली", "nepali", "nepali"),
    ("राम्रो", "ramro", "ramro"),
    ("घर", "ghar", "ghar"),                      # final schwa deleted
    ("म", "ma", "ma"),                           # monosyllable keeps schwa
    ("छ", "chha", "xa"),
    ("छैन", "chhaina", "xaina"),
    ("गर्छ", "garchha", "garxa"),                # schwa kept after conjunct
    ("हुन्छ", "hunchha", "hunxa"),
    ("मान्छे", "manchhe", "manxe"),               # informal spellings from the TransliterationLM test-set
    ("गर्नु", "garnu", "garnu"),
    ("तपाईं", "tapai", "tapai"),
    ("आज", "aaj", "aja"),
    ("नमस्ते", "namaste", "namaste"),
])
def test_words(deva, std, cas):
    assert S.word(deva) == std
    assert C.word(deva) == cas


def test_conjuncts_and_nasals():
    assert S.word("क्षेत्र") == "kshetra"
    assert S.word("ज्ञान") == "gyan"
    assert S.word("श्रीमान्") == "shriman"
    assert S.word("स्वास्थ्य") == "swasthya"
    assert S.word("पञ्च") == "pancha"
    assert S.word("संसार") == "sansar"           # anusvara before dental -> n
    assert S.word("सम्बन्ध") == "sambandha"
    assert S.word("हुँ") == "hun"                # chandrabindu
    assert S.word("विद्यालय") == "bidyalay"
    assert S.word("सुन्दर") == "sundar"
    assert S.word("पर्छ।") == "parchha."          # glued danda


def test_numbers_and_punct():
    assert S("२०८१ साल") == "2081 sal"
    assert S("१५.५ जना") == "15.5 jana"
    assert S("५० रुपैयाँ") .startswith("50 ")
    assert S("म घर जान्छु।") == "ma ghar janchhu."
    assert C("म घर जान्छु।") == "ma ghar janxu."


def test_loanwords_and_code_switch():
    assert S("कम्प्युटरमा") == "computerma"
    assert S("मोबाइलहरू") == "mobileharu"
    assert S("मेरो स्कुल") == "mero school"
    assert S("मेरो hello world") == "mero hello world"      # Latin passes through
    assert Romanizer("standard", loanwords=False).word("मोबाइल") == "mobail"


def test_real_sentences():
    assert S("तपाईंलाई कस्तो छ") == "tapailai kasto chha"
    assert S("आज मौसम राम्रो छ") == "aaj mausam ramro chha"
    assert C("आज मौसम राम्रो छ") == "aja mausam ramro xa"
    assert S("काठमाडौं नेपालको राजधानी हो") == "kathmandu nepalko rajdhani ho" or \
        S("काठमाडौं नेपालको राजधानी हो").startswith("kathmandu nepal")


def test_streaming_romanizer_matches_offline_and_is_fast():
    text = "म आज काठमाडौं जान्छु र कम्प्युटरमा काम गर्छु"
    sr = StreamingRomanizer("standard")
    words = text.split()
    final = None
    for i in range(1, len(words) + 1):
        final = sr.update(" ".join(words[:i]), final=i == len(words))
        assert final["stable_words"] == (i - 1 if i < len(words) else len(words))
    assert final["romanized"] == romanize(text)
    t0 = time.perf_counter()
    for _ in range(2000):
        romanize(text)
    per_call_us = (time.perf_counter() - t0) / 2000 * 1e6
    assert per_call_us < 2000       # (cached words) -> negligible vs. acoustic model


def test_end_to_end_api_offline_and_streaming(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentencepiece")
    from shrota3.model import ShrotaCTC, make_config
    from shrota3.tokenizer import SpmTokenizer
    from shrota3.infer import ShrotaASR, CHUNK_SAMPLES

    texts = ["म आज घर जान्छु", "तपाईंलाई कस्तो छ", "नेपाल राम्रो देश हो", "हामी स्कुल जान्छौं", "काठमाडौं नेपालको राजधानी हो"] * 20
    tk = SpmTokenizer.train(texts, tmp_path / "spm", vocab_size=60)
    cfg = make_config("tiny", tk.vocab_size)
    m = ShrotaCTC(cfg).eval()
    torch.save({"ema": m.state_dict(), "model_cfg": cfg.to_dict(), "step": 0}, tmp_path / "m.pt")
    asr = ShrotaASR(ckpt=str(tmp_path / "m.pt"), spm=str(tmp_path / "spm.model"))
    wave = (np.random.RandomState(0).randn(16000 * 2) * 0.05).astype(np.float32)

    both = asr.transcribe(wave, "both")
    assert set(both) == {"devanagari", "romanized", "pairs"}
    assert " ".join(asr.transcribe(wave, "devanagari").split()) == both["devanagari"]
    assert asr.transcribe(wave, "romanized") == both["romanized"]
    assert both["romanized"] == romanize(both["devanagari"])

    evs = list(asr.stream((wave[i:i + 1600] for i in range(0, len(wave), 1600)), "both"))
    assert evs[-1]["final"] and len(evs) == len(wave) // CHUNK_SAMPLES + 1
    assert evs[-1]["text"]["devanagari"] == " ".join(asr.devanagari(wave, chunk=8).split())   # streaming == chunk-masked offline
    with pytest.raises(ValueError):
        asr.render("नेपाली", "klingon")


def test_casual_f_for_pha_standard_keeps_ph():
    assert C.word("फल") == "fal" and S.word("फल") == "phal"
    assert C.word("आफ्नो").endswith("fno") and "ph" in S.word("आफ्नो")
    assert C.word("हुन्छ") == "hunxa" and C.word("मान्छे") == "manxe"
