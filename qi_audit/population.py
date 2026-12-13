"""Population statistics: how many documents in a reference corpus contain a value.

A value seen in 1 of N documents carries about log2(N) bits towards singling a
document out; a value seen everywhere carries none. This is the k-anonymity view
of a quasi-identifier, estimated from text.
"""
from __future__ import annotations

import math
import re

from .text import fold, tokens


class Population:
    def __init__(self, texts: list[str]):
        self.n = len(texts)
        self.folded = [" " + " ".join(tokens(t)) + " " for t in texts]
        self.index: dict[str, set[int]] = {}
        for i, t in enumerate(self.folded):
            for tok in set(t.split()):
                self.index.setdefault(tok, set()).add(i)
        self._cache: dict[str, int] = {}
        # Words the corpus also writes in lowercase are ordinary words ("martial", "state");
        # words only ever capitalised are proper names ("Erzincan", "Ankara").
        self.lower_words = {fold(m.group()) for t in texts for m in re.finditer(r"(?<![\w’'])[a-z][\w’'-]*", t)}
        from .generalize import doc_country
        self.countries = [doc_country(t) for t in texts]

    def df(self, value: str) -> int:
        """Number of documents containing the whole folded value as a phrase."""
        toks = tokens(value)
        if not toks:
            return self.n
        key = " ".join(toks)
        if key in self._cache:
            return self._cache[key]
        docs = None
        for t in toks:
            s = self.index.get(t, set())
            docs = s if docs is None else docs & s
            if not docs:
                break
        needle = " " + key + " "
        count = sum(1 for i in (docs or ()) if needle in self.folded[i])
        self._cache[key] = count
        return count

    def bits(self, value: str) -> float:
        """Identifying information of a value, in bits: -log2((df + 1) / (N + 1)).
        A value only the released document contains gets about log2(N + 1)."""
        return -math.log2((self.df(value) + 1) / (self.n + 1))

    def home_country(self, value: str) -> str | None:
        """The one country every population document mentioning `value` is about, if the
        value appears in at least three documents and they all agree. A data-driven
        gazetteer: 'Ankara' -> Turkey; a place seen once gets no country."""
        toks = tokens(value)
        if not toks:
            return None
        needle = " " + " ".join(toks) + " "
        docs = set.intersection(*(self.index.get(t, set()) for t in toks))
        found = {self.countries[i] for i in docs if needle in self.folded[i]}
        hits = sum(1 for i in docs if needle in self.folded[i])
        if hits >= 3 and len(found) == 1:
            return next(iter(found))
        return None

    def is_ordinary(self, word: str) -> bool:
        return fold(word) in self.lower_words

    def token_df(self, tok: str) -> int:
        return len(self.index.get(fold(tok), ()))


_NUM = re.compile(r"\d")


def has_digit(s: str) -> bool:
    return bool(_NUM.search(s))
