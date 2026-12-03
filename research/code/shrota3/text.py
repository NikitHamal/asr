"""Nepali ASR text normalisation.

`normalize_asr` produces the *training/eval target*: NFC, zero-width chars removed, punctuation and
dandas dropped, ASCII digits -> Devanagari digits, Latin lower-cased, single spaces.

`lenient_key` collapses spellings that Nepali writers (and the SLR54 / FLEURS references themselves)
use inconsistently, so we can report an *orthography-lenient* WER next to the strict WER.  The strict
number is the headline; the lenient one tells us how much of the error is spelling noise rather than
acoustic failure.
"""
from __future__ import annotations
import re
import unicodedata

_ZW = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_DIGITS = str.maketrans("0123456789", "\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f")
_DROP = re.compile(r"[\u0964\u0965\u0970]")
_NON_TEXT = re.compile(r"[^\u0900-\u097f a-z]")
_SPACES = re.compile(r"\s+")

# lenient (spelling-insensitive) folds
_LENIENT = str.maketrans({
    "\u0940": "\u093f",  # ी -> ि
    "\u0942": "\u0941",  # ू -> ु
    "\u0901": "\u0902",  # ँ -> ं
    "\u0908": "\u0907",  # ई -> इ
    "\u090a": "\u0909",  # ऊ -> उ
    "\u093c": None,      # nukta
    "\u0919": "\u0928",  # ङ -> न
    "\u091e": "\u0928",  # ञ -> न
    "\u0937": "\u0936",  # ष -> श
})


def normalize_asr(text: str) -> str:
    t = unicodedata.normalize("NFC", text).translate(_ZW).lower().translate(_DIGITS)
    t = _DROP.sub(" ", t)
    t = _NON_TEXT.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


def lenient_key(text: str) -> str:
    return normalize_asr(text).translate(_LENIENT)


def lenient_words(text: str) -> list[str]:
    return lenient_key(text).split()


def devanagari_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("\u0900" <= c <= "\u097f" for c in letters) / len(letters)
