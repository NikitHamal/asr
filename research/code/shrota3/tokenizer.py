"""SentencePiece-unigram tokenizer. id 0 is the CTC blank (SentencePiece <pad> piece)."""
from __future__ import annotations
from pathlib import Path
from typing import Iterable

from shrota3.text import normalize_asr

BLANK = 0


class SpmTokenizer:
    def __init__(self, model_path: str | Path):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=str(model_path))
        self.vocab_size = self.sp.get_piece_size()
        assert self.sp.id_to_piece(0) == "<blank>", "piece 0 must be the CTC blank"

    def encode(self, text: str) -> list[int]:
        return self.sp.encode(normalize_asr(text), out_type=int)

    def pieces(self, text: str) -> list[str]:
        return self.sp.encode(normalize_asr(text), out_type=str)

    def piece(self, i: int) -> str:
        return self.sp.id_to_piece(i)

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode([i for i in ids if i != BLANK])

    @staticmethod
    def collapse(ids: Iterable[int]) -> list[int]:
        out, prev = [], -1
        for i in ids:
            i = int(i)
            if i != prev and i != BLANK:
                out.append(i)
            prev = i
        return out

    @staticmethod
    def train(texts: Iterable[str], prefix: str | Path, vocab_size: int = 512) -> "SpmTokenizer":
        import sentencepiece as spm
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(normalize_asr(t) for t in texts),
            model_prefix=str(prefix), vocab_size=vocab_size, model_type="unigram",
            character_coverage=1.0, pad_id=0, pad_piece="<blank>", unk_id=1, bos_id=-1, eos_id=-1,
            normalization_rule_name="identity", add_dummy_prefix=True, remove_extra_whitespaces=True,
            hard_vocab_limit=False, input_sentence_size=2_000_000, shuffle_input_sentence=True,
            num_threads=16, split_by_unicode_script=False, max_sentencepiece_length=12)
        return SpmTokenizer(str(prefix) + ".model")
