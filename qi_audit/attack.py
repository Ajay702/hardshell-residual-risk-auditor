"""Linkage attack: can an adversary tell which case a released document is?

The adversary holds a register of public background knowledge, one record per case:
every entity value the TAB annotators marked in the original judgment (names, dates,
places, organisations, amounts, codes...). The pool is all 254 dev and test cases.
Each released test document is used as a BM25 query against the register; the
attack succeeds at rank 1 (or within the top 5) when the true case comes back.

A second, stronger adversary indexes the full original judgments instead.
"""
from __future__ import annotations

import math
from collections import Counter

from .text import tokens

STOP = set("the a an of and or to in on at by for with from that this is was were be been has had have "
           "it its as which who whom not no his her their he she they them there than then also any all "
           "such under s".split())


def terms(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOP and len(t) > 1]


class BM25:
    def __init__(self, docs: dict[str, list[str]], k1: float = 1.2, b: float = 0.75):
        self.ids = list(docs)
        self.tf = [Counter(docs[i]) for i in self.ids]
        self.len = [len(docs[i]) for i in self.ids]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(t for c in self.tf for t in c)
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.k1, self.b = k1, b
        # Query terms are used once each, so each (term, doc) contribution is fixed:
        # precompute postings of contributions for fast scoring.
        self.post: dict[str, list[tuple[int, float]]] = {}
        for j, (tf, ln) in enumerate(zip(self.tf, self.len)):
            norm = k1 * (1 - b + b * ln / self.avg)
            for t, f in tf.items():
                self.post.setdefault(t, []).append((j, self.idf[t] * f * (k1 + 1) / (f + norm)))

    def scores(self, query: list[str]) -> list[float]:
        out = [0.0] * len(self.ids)
        for t in set(query):
            for j, w in self.post.get(t, ()):
                out[j] += w
        return out

    def rank_of(self, query: list[str], true_id: str) -> int:
        sc = self.scores(query)
        mine = sc[self.ids.index(true_id)]
        return 1 + sum(1 for s in sc if s > mine)


def register(docs) -> dict[str, list[str]]:
    reg = {}
    for d in docs:
        values = {d.text[s:e] for ent in d.entities.values() for s, e in ent.mentions}
        reg[d.doc_id] = [t for v in sorted(values) for t in terms(v)]
    return reg


def attack(index: BM25, released_texts: dict[str, str]) -> dict[str, int]:
    """Rank of the true case for each released document (1 = re-identified)."""
    return {doc_id: index.rank_of(terms(text), doc_id) for doc_id, text in released_texts.items()}


def evidence(index: BM25, released_text: str, true_id: str, top: int = 8) -> list[tuple[str, float]]:
    """Query terms that contribute most to matching the true case."""
    i = index.ids.index(true_id)
    tf, ln = index.tf[i], index.len[i]
    norm = index.k1 * (1 - index.b + index.b * ln / index.avg)
    contrib = []
    for t in set(terms(released_text)) & index.idf.keys():
        f = tf.get(t)
        if f:
            contrib.append((t, index.idf[t] * f * (index.k1 + 1) / (f + norm)))
    return sorted(contrib, key=lambda x: -x[1])[:top]
