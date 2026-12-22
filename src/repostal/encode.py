"""Text to model input, exactly as the trainer built it.

The trainer splits text into repostal's words and separators, then encodes those as
pre-tokenized input with the model's tokenizer. Here the split is the bundle's word
pattern run by a tokenizers `Split` pre-tokenizer on the raw text (so no splitting code
of our own), and the encoding is the bundle's unchanged tokenizer. The bundle step checks
that ids and word spans equal the trainer's on the test sets.
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass

from tokenizers import Regex, Tokenizer, pre_tokenizers

# Not encodable as UTF-8, which the tokenizer needs. Replaced one for one, so offsets hold.
_SURROGATE = re.compile("[\ud800-\udfff]")


@dataclass(frozen=True)
class Encoded:
    """Model input for one text: piece ids, then per word its character span and the
    index of its first piece (the piece whose prediction is the word's label)."""

    ids: list[int]
    spans: list[tuple[int, int]]
    first: list[int]
    truncated: bool


def is_word(token: str) -> bool:
    """False for separators. The split yields a separator only as a single character that
    is not a letter, mark or digit; words never are such a character."""
    return len(token) > 1 or unicodedata.category(token)[0] in "LMN"


class Encoder:
    """Encodes texts with a bundle's word pattern and tokenizer."""

    def __init__(self, path: str, meta: dict):
        self.tokenizer = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        self.tokenizer.no_padding()  # a tokenizer.json may carry padding; rows run unpadded
        words = meta["words"]
        self.split = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(words["space"]), "removed"),
            pre_tokenizers.Split(Regex(words["token"]), "isolated"),
        ])

    def encode_batch(self, texts: list[str]) -> list[Encoded]:
        tokens = [self.split.pre_tokenize_str(_SURROGATE.sub("\ufffd", t)) for t in texts]
        encs = self.tokenizer.encode_batch([[s for s, _ in ts] for ts in tokens],
                                           is_pretokenized=True)
        out = []
        for ts, e in zip(tokens, encs):
            spans, first, prev = [], [], None
            for i, w in enumerate(e.word_ids):
                if w is not None and w != prev and is_word(ts[w][0]):
                    spans.append(ts[w][1])
                    first.append(i)
                prev = w
            out.append(Encoded(e.ids, spans, first, bool(e.overflowing)))
        return out
