"""Glue: baseline substitution, auditor training (dev only) and auditing a split."""
from __future__ import annotations

import random

from .auditor import Analysis, Auditor, Params
from .baseline import substitute
from .model import Logistic
from .population import Population
from .tab import load_spacy_cache, load_split


def prepare(split: str):
    docs = load_split(split)
    ner = load_spacy_cache(split)
    released = {d.doc_id: substitute(d.text, ner.get(d.doc_id, [])) for d in docs}
    return docs, ner, released


def analyse_all(auditor: Auditor, docs, ner, released, pop: Population, score=True) -> list[Analysis]:
    return [auditor.analyse(d.doc_id, d.text, released[d.doc_id], ner.get(d.doc_id, []), pop, score)
            for d in docs]


def folds(ids: list[str], k: int, seed: int = 11) -> list[set[str]]:
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return [set(ids[i::k]) for i in range(k)]


def fit_dev(k_folds: int = 5):
    """Train on dev. Returns the final auditor (trained on all of dev), the dev
    analyses scored out-of-fold (for threshold tuning without leakage), and the dev data."""
    docs, ner, released = prepare("dev")
    lexicon = Auditor.learn_lexicon(docs)
    pop = Population([d.text for d in docs])
    base = Auditor(Logistic(), lexicon)
    analyses = analyse_all(base, docs, ner, released, pop, score=False)
    by_id = {d.doc_id: d for d in docs}
    X, y, groups = Auditor.training_rows(analyses, by_id)
    final = Logistic().fit(X, y)
    # Out-of-fold probabilities for tuning.
    oof = [0.0] * len(X)
    for fold in folds([d.doc_id for d in docs], k_folds):
        tr = [i for i, g in enumerate(groups) if g not in fold]
        m = Logistic().fit([X[i] for i in tr], [y[i] for i in tr])
        for i, g in enumerate(groups):
            if g in fold:
                oof[i] = m.score(X[i])
    i = 0
    for a in analyses:
        for e in a.entities:
            e.p = oof[i]
            i += 1
    return Auditor(final, lexicon, Params()), analyses, (docs, ner, released, pop), (X, y)
