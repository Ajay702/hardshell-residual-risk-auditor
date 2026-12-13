"""The residual-risk auditor. Runs on text the substitution layer has already
processed and decides what else to generalise, and how far.

  1. candidates  find quasi-identifying spans that survived substitution
  2. coref       group them into entities, add the mentions detection missed
  3. score       p = probability an entity is identifying (classifier trained on the
                 dev split), bits = how rare its value is in the population
  4. decide      every entity with p >= tau is generalised to the first rung whose value
                 at least k documents share; then, while the document's exposure
                 (sum of p * bits over what is left) is above the budget, take the
                 rung with the best exposure drop per token changed. Exposure only
                 counts values shared by fewer than k documents.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import candidates as cand_mod
from .coref import Cluster, cluster
from .generalize import doc_country, ladder, rung_bits
from .model import Logistic, cluster_label, features
from .population import Population
from .release import Edit, Released
from .text import WORD, tokens


@dataclass
class Params:
    tau: float = 0.5          # p at or above which an entity is always generalised
    tau_low: float = 0.15     # p below which an entity is never touched
    k: int = 5                # a kept value must be shared by at least k documents
    budget: float = 12.0      # exposure budget per document, in bits

    def as_dict(self):
        return {"tau": self.tau, "tau_low": self.tau_low, "k": self.k, "budget": self.budget}


@dataclass
class Entity:
    cluster: Cluster
    canonical: str
    p: float
    bits0: float
    rungs: list
    rung_bits: list[float]
    n_tokens: int
    feats: dict = field(default_factory=dict)

    def bits_at(self, level: int) -> float:
        return self.bits0 if level == 0 else self.rung_bits[level - 1]


@dataclass
class Analysis:
    doc_id: str
    text: str
    released: Released
    entities: list[Entity]
    country: str | None
    n_pop: int
    pop: Population | None = None


@dataclass
class Decision:
    entity: Entity
    level: int
    reason: str    # "p>=tau", "budget", "contains", "kept"


@dataclass
class Report:
    doc_id: str
    released: Released
    decisions: list[Decision]
    exposure_before: float
    exposure_after: float
    budget: float
    tokens_total: int
    tokens_changed: int

    @property
    def masked_spans(self):
        return self.released.spans


class Auditor:
    def __init__(self, model: Logistic, lexicon: dict[str, set[str]] | None = None, params: Params | None = None):
        self.model = model
        self.lexicon = lexicon or {}
        self.params = params or Params()

    # ---- training -------------------------------------------------------------------
    @staticmethod
    def learn_lexicon(docs) -> dict[str, set[str]]:
        """Lowercase occupation / role / event phrases that dev-split annotators marked
        as quasi-identifying in at least two different documents."""
        seen: dict[str, dict[str, set[str]]] = {"OCCUPATION": {}, "EVENT": {}}
        for d in docs:
            for ent in d.entities.values():
                if not ent.is_quasi or ent.entity_type not in ("DEM", "MISC"):
                    continue
                for s, e in ent.mentions:
                    phrase = d.text[s:e].strip()
                    if not phrase or not phrase[0].islower() or len(phrase.split()) > 3 or any(c.isdigit() for c in phrase):
                        continue
                    key = "OCCUPATION" if ent.entity_type == "DEM" else "EVENT"
                    seen[key].setdefault(phrase.lower(), set()).add(d.doc_id)
        return {k: {p for p, ds in v.items() if len(ds) >= 2 and len(p) >= 4} for k, v in seen.items()}

    @staticmethod
    def training_rows(analyses: list[Analysis], docs_by_id) -> tuple[list[dict], list[float], list[str]]:
        X, y, groups = [], [], []
        for a in analyses:
            doc = docs_by_id[a.doc_id]
            for ent in a.entities:
                X.append(ent.feats)
                y.append(cluster_label(doc, ent.cluster))
                groups.append(a.doc_id)
        return X, y, groups

    # ---- analysis -------------------------------------------------------------------
    def analyse(self, doc_id: str, text: str, released: Released, ner, pop: Population,
                score: bool = True) -> Analysis:
        cands = cand_mod.generate(text, released, ner, pop, self.lexicon)
        clusters = cluster(text, cands, released)
        secs = cand_mod.sections(text)
        country = doc_country(text)
        ents = []
        for cl in clusters:
            canon = cl.canonical(text)
            f = features(text, cl, pop, secs)
            rungs = ladder(cl.kind, canon, pop, country)
            ents.append(Entity(
                cluster=cl, canonical=canon,
                p=self.model.score(f) if score else 0.0,
                bits0=pop.bits(canon), rungs=rungs,
                rung_bits=[rung_bits(r, pop) for r in rungs],
                n_tokens=sum(len(WORD.findall(text[m.start:m.end])) for m in cl.mentions) or 1,
                feats=f,
            ))
        return Analysis(doc_id, text, released, ents, country, pop.n, pop)

    # ---- decision -------------------------------------------------------------------
    def decide(self, a: Analysis, params: Params | None = None) -> Report:
        P = params or self.params
        kbits = -math.log2((P.k + 1) / (a.n_pop + 1))
        level = {i: 0 for i in range(len(a.entities))}
        reason = {i: "kept" for i in range(len(a.entities))}
        for i, e in enumerate(a.entities):
            if e.p >= P.tau and e.rungs:
                lv = next((j + 1 for j, b in enumerate(e.rung_bits) if b <= kbits), len(e.rungs))
                level[i], reason[i] = lv, "p>=tau"

        def eff(b: float) -> float:
            # A value at least k documents share is k-anonymous on its own: it adds no exposure.
            return b if b > kbits else 0.0

        def exposure(lv) -> float:
            return sum(e.p * eff(e.bits_at(lv[i])) for i, e in enumerate(a.entities))

        before = exposure({i: 0 for i in level})
        cur = exposure(level)
        while cur > P.budget:
            best, best_ratio = None, 0.0
            for i, e in enumerate(a.entities):
                if e.p < P.tau_low or level[i] >= len(e.rungs):
                    continue
                gain = e.p * (eff(e.bits_at(level[i])) - eff(e.bits_at(level[i] + 1)))
                cost = e.n_tokens * (1.0 if level[i] == 0 else 0.5)
                if gain > 1e-9 and gain / cost > best_ratio:
                    best, best_ratio = i, gain / cost
            if best is None:
                break
            level[best] += 1
            if reason[best] == "kept":
                reason[best] = "budget"
            cur = exposure(level)

        # A generalised name must not survive inside a longer entity that was kept
        # ('Leeds' generalised, 'Leeds Employment Tribunal' kept): raise those one level.
        hidden = {a.text[m.start:m.end] for i, e in enumerate(a.entities) if level[i]
                  and e.cluster.kind in ("PLACE", "ORG", "PERSON", "OTHER") for m in e.cluster.mentions}
        hidden = [re.compile(r"(?<!\w)" + re.escape(h) + r"(?!\w)") for h in hidden if len(h) >= 3]
        for i, e in enumerate(a.entities):
            if level[i] == 0 and e.rungs and any(rx.search(a.text[m.start:m.end]) and
                                                 a.text[m.start:m.end] != rx.pattern
                                                 for m in e.cluster.mentions for rx in hidden):
                level[i], reason[i] = 1, "contains"
        cur = exposure(level)

        rel = Released(a.released.original, list(a.released.edits))
        decisions = []
        changed = 0
        for i, e in enumerate(a.entities):
            decisions.append(Decision(e, level[i], reason[i]))
            if level[i] == 0:
                continue
            for m in e.cluster.mentions:
                surface = a.text[m.start:m.end]
                chosen = e.rungs[level[i] - 1]
                rungs = ladder(e.cluster.kind, surface, a.pop, a.country)
                rung = next((r for r in rungs if r[0] == chosen[0]), None)
                if rung is None:
                    if chosen[0] != "suppressed":
                        continue  # this mention is already no more specific than the chosen rung
                    rung = rungs[-1]
                if rel.add(Edit(m.start, m.end, rung[1], "auditor", e.cluster.kind, rung[0], e.cluster.cid)):
                    changed += len(WORD.findall(surface))
        return Report(a.doc_id, rel, decisions, before, cur, P.budget,
                      len(tokens(a.text)), changed)
