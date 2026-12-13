"""Stdlib port of the TAB metrics (evaluation.py, Pilan et al. 2022, MIT).

Same definitions as the official script:
  * entity-level recall: an entity counts as protected only if every mention that
    needs masking is masked (micro-averaged over annotators);
  * token-level recall over the \\w+ tokens of the mentions;
  * uniform token-level precision: a masked token is a true positive for every
    annotator who also masked it.
One difference: the official script uses spaCy POS tags to ignore determiners,
adpositions, particles and conjunctions inside a mention. Here a closed word list
stands in for those tags. evaluate.py cross-checks both scorers when spaCy is
available (results/scorer_check.json).
"""
from __future__ import annotations

import re
from bisect import bisect_right

from .tab import Doc

TOKENS_TO_IGNORE = {"mr", "mrs", "ms", "no", "nr", "about"}
CHARACTERS_TO_IGNORE = set(" ,.-;:/&()[]–'\" ’“”")
# Closed-class words standing in for spaCy's ADP / PART / CCONJ / DET tags.
CLOSED_CLASS = set("""
a an the this that these those some any each every either neither no another such what which whose
all both half
of in on at by for with from to into onto upon about above below between among through during before after
over under within without against along across behind beyond near off out up down since until till via per
as than like toward towards around despite concerning regarding including excluding plus
and or but nor yet so
not 's ’s '
""".split())

_TOKEN = re.compile(r"\w+|[^\w\s]")
_WORD = re.compile(r"\w+")


def _ignorable(tok: str) -> bool:
    t = tok.lower()
    return t in CLOSED_CLASS or t in TOKENS_TO_IGNORE


class Masked:
    """A system output: masked character spans for one document."""

    def __init__(self, spans):
        self.spans = sorted((int(s), int(e)) for s, e in spans)
        self.offsets = {i for s, e in self.spans for i in range(s, e)}


def mention_masked(text: str, masked: Masked, start: int, end: int) -> bool:
    uncovered = set(range(start, end)) - masked.offsets
    if uncovered:
        # Expand to whole tokens, as spaCy's char_span(alignment_mode="expand") does.
        for m in _TOKEN.finditer(text, max(0, start - 40), min(len(text), end + 40)):
            if m.end() <= start or m.start() >= end:
                continue
            if _ignorable(m.group()):
                uncovered -= set(range(m.start(), m.end()))
    uncovered = {i for i in uncovered if text[i] not in CHARACTERS_TO_IGNORE}
    return not uncovered


def entity_masked(doc: Doc, masked: Masked, ent) -> bool:
    for (s, e), need in zip(ent.mentions, ent.mention_needs_mask):
        if need and not mention_masked(doc.text, masked, s, e):
            return False
    return True


def _entities(doc: Doc, direct: bool, quasi: bool):
    for ent in doc.entities.values():
        if not ent.needs_mask:
            continue
        if ent.is_direct and not direct:
            continue
        if not ent.is_direct and not quasi:
            continue
        yield ent


def entity_recall(docs: list[Doc], outputs: dict[str, Masked], direct=True, quasi=True,
                  per_doc=False):
    hit = tot = 0
    by_doc = {}
    for doc in docs:
        m = outputs[doc.doc_id]
        h = t = 0
        for ent in _entities(doc, direct, quasi):
            t += 1
            h += entity_masked(doc, m, ent)
        by_doc[doc.doc_id] = (h, t)
        hit += h
        tot += t
    r = hit / tot if tot else 0.0
    return (r, by_doc) if per_doc else r


def token_recall(docs: list[Doc], outputs: dict[str, Masked], direct=True, quasi=True,
                 by_type=False):
    hit, tot = {}, {}
    for doc in docs:
        m = outputs[doc.doc_id]
        for ent in _entities(doc, direct, quasi):
            for s, e in ent.mentions:
                for w in _WORD.finditer(doc.text, s, e):
                    tot[ent.entity_type] = tot.get(ent.entity_type, 0) + 1
                    if mention_masked(doc.text, m, w.start(), w.end()):
                        hit[ent.entity_type] = hit.get(ent.entity_type, 0) + 1
    if by_type:
        return {k: hit.get(k, 0) / v for k, v in tot.items()}
    n = sum(tot.values())
    return sum(hit.values()) / n if n else 0.0


def _annotator_intervals(doc: Doc):
    out = []
    for ent in doc.entities.values():
        if ent.needs_mask:
            for (s, e), need in zip(ent.mentions, ent.mention_needs_mask):
                if need:
                    out.append((s, e, ent.annotator))
    out.sort()
    return out


def token_precision(docs: list[Doc], outputs: dict[str, Masked]) -> float:
    tp = sysm = 0.0
    for doc in docs:
        n_ann = len(doc.annotators)
        intervals = _annotator_intervals(doc)
        starts = [iv[0] for iv in intervals]
        maxlen = max((iv[1] - iv[0] for iv in intervals), default=0)
        for s, e in outputs[doc.doc_id].spans:
            for w in _WORD.finditer(doc.text, s, e):
                a, b = w.start(), w.end()
                anns = set()
                for i in range(bisect_right(starts, a - maxlen - 1), bisect_right(starts, a)):
                    cs, ce, who = intervals[i]
                    if cs <= a and ce >= b:
                        anns.add(who)
                tp += len(anns)
                sysm += n_ann
    return tp / sysm if sysm else 0.0


def evaluate(docs: list[Doc], outputs: dict[str, Masked]) -> dict:
    rec = token_recall(docs, outputs)
    prec = token_precision(docs, outputs)
    return {
        "recall_direct_entities": entity_recall(docs, outputs, True, False),
        "recall_quasi_entities": entity_recall(docs, outputs, False, True),
        "recall_all_entities": entity_recall(docs, outputs, True, True),
        "token_recall": rec,
        "token_recall_by_type": token_recall(docs, outputs, by_type=True),
        "token_precision": prec,
        "token_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
    }
