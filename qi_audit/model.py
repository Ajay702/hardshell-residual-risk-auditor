"""Per-entity risk classifier: the probability that annotators would mark an entity
as identifying. Plain logistic regression on sparse named features, trained with
SGD on soft labels (the share of annotators who masked each mention). Stdlib only.
"""
from __future__ import annotations

import json
import math
import random
import re

from .candidates import Candidate, section_at
from .coref import Cluster
from .generalize import doc_country
from .lexicon import BOILERPLATE, COUNTRIES, ORG_HEADS
from .population import Population
from .text import fold, norm_value, tokens

PREV_WORDS = {"in", "at", "of", "by", "from", "near", "to", "the", "a", "his", "her", "their", "as", "with", "for"}


def features(text: str, cl: Cluster, pop: Population, secs) -> dict[str, float]:
    canon = cl.canonical(text)
    value = norm_value(canon)
    toks = value.split()
    first = cl.mentions[0]
    f: dict[str, float] = {"bias": 1.0, f"kind={cl.kind}": 1.0}
    for s in cl.sources:
        f[f"src={s.split(':')[0]}"] = 1.0
        f[f"src={s}"] = 1.0
    bits = pop.bits(value)
    f["bits"] = bits / 8
    f[f"bits|{cl.kind}"] = bits / 8
    f["n_mentions"] = math.log1p(len(cl.mentions))
    f["n_tokens"] = math.log1p(len(toks))
    f["digit"] = float(any(c.isdigit() for c in canon))
    f["capitalised"] = float(canon[:1].isupper())
    sec = section_at(secs, first.start)
    f[f"section={sec}"] = 1.0
    f["law_share"] = sum(section_at(secs, m.start) == "LAW" for m in cl.mentions) / len(cl.mentions)
    f["first_pos"] = first.start / max(1, len(text))
    if toks:
        if pop.token_df(toks[-1]) >= 3:  # only heads common enough to generalise
            f[f"head={toks[-1]}"] = 1.0
        dfs = [pop.token_df(t) / max(1, pop.n) for t in toks]
        f["min_tok_df"] = min(dfs)
        f["max_tok_df"] = max(dfs)
        f["all_generic"] = float(min(dfs) > 0.2)
        f["org_head"] = float(toks[-1] in ORG_HEADS)
    f["boilerplate"] = float(value in BOILERPLATE or value.startswith("european ") or "convention" in toks)
    f["country"] = float(any(fold(c) == value or fold(d) == value for c, d in COUNTRIES.items()))
    own = doc_country(text)
    f["own_country"] = float(bool(own) and value in (fold(own), fold(COUNTRIES[own])))
    prev = re.findall(r"[\w’']+", text[max(0, first.start - 20):first.start])
    if prev and fold(prev[-1]) in PREV_WORDS:
        f[f"prev={fold(prev[-1])}"] = 1.0
    return f


class Logistic:
    def __init__(self, weights: dict[str, float] | None = None):
        self.w = dict(weights or {})

    def score(self, f: dict[str, float]) -> float:
        z = sum(self.w.get(k, 0.0) * v for k, v in f.items())
        return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))

    def fit(self, X: list[dict[str, float]], y: list[float], epochs: int = 40, lr: float = 0.05,
            l2: float = 1e-3, seed: int = 7) -> "Logistic":
        rng = random.Random(seed)
        idx = list(range(len(X)))
        for ep in range(epochs):
            rng.shuffle(idx)
            step = lr / (1 + ep * 0.1)
            for i in idx:
                f, target = X[i], y[i]
                g = self.score(f) - target
                for k, v in f.items():
                    w = self.w.get(k, 0.0)
                    self.w[k] = w - step * (g * v + l2 * w)
        return self

    def to_json(self) -> str:
        return json.dumps({k: round(v, 5) for k, v in sorted(self.w.items()) if abs(v) > 1e-4})

    @classmethod
    def from_json(cls, s: str) -> "Logistic":
        return cls(json.loads(s))


def _coverage(doc) -> dict[str, set[int]]:
    if not hasattr(doc, "_cov"):
        cov = {a: set() for a in doc.annotators}
        for ent in doc.entities.values():
            for (s, e), need in zip(ent.mentions, ent.mention_needs_mask):
                if need:
                    cov[ent.annotator].update(range(s, e))
        doc._cov = cov
    return doc._cov


def mention_label(doc, start: int, end: int) -> float:
    """Share of annotators whose identifying mentions cover most of this span."""
    cov = _coverage(doc)
    if not cov or end <= start:
        return 0.0
    span = range(start, end)
    return sum(sum(i in c for i in span) / (end - start) >= 0.5 for c in cov.values()) / len(cov)


def cluster_label(doc, cl: Cluster) -> float:
    return sum(mention_label(doc, m.start, m.end) for m in cl.mentions) / len(cl.mentions)


__all__ = ["features", "Logistic", "cluster_label", "Candidate", "tokens"]
