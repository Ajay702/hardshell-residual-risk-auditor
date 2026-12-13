"""Group candidate mentions into entities, and find the mentions detection missed.

TAB counts an entity as protected only if every one of its mentions is masked, so a
generalisation has to reach 'the Sinop Assize Court', 'the Assize Court' and every
other way the text names the same thing. Rules, in order:
  1. same canonical value (case, accents and leading articles ignored);
  2. an alias declared in the text: Full Name (“the Short Name”);
  3. a shorter organisation/place name whose words are a subset of a longer one with
     the same head word ('State Security Court' -> 'Istanbul State Security Court');
  4. people by surname.
Then every remaining verbatim occurrence of any surface form is added as a mention.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .candidates import Candidate
from .release import Released
from .text import find_all, norm_value


@dataclass
class Cluster:
    cid: str
    kind: str
    mentions: list[Candidate] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)

    def texts(self, text: str) -> list[str]:
        return [text[m.start:m.end] for m in self.mentions]

    def canonical(self, text: str) -> str:
        return max(self.texts(text), key=len)


ALIAS_RE = re.compile(r"([A-Z][^()“”\"]{2,80}?)\s*\((?:hereinafter\s+)?[“\"]the ([A-Z][^”\"]{1,40})[”\"]\)")


PRIORITY = ["PERSON", "ORG", "PLACE", "DEM", "OCCUPATION", "KIN", "MONEY", "QUANTITY", "DATE", "NUMBER",
            "CODE", "EVENT", "LAW", "OTHER"]


def _key(kind: str, value: str) -> str:
    toks = value.split()
    if kind == "PERSON" and toks:
        return "PERSON:" + toks[-1]
    return "V:" + value


def cluster(text: str, cands: list[Candidate], released: Released) -> list[Cluster]:
    by_key: dict[str, Cluster] = {}
    order: list[str] = []
    for c in cands:
        value = norm_value(text[c.start:c.end])
        if not value:
            continue
        k = _key(c.kind, value)
        if k not in by_key:
            by_key[k] = Cluster(f"c{len(order) + 1}", c.kind)
            order.append(k)
        cl = by_key[k]
        cl.mentions.append(c)
        cl.sources.add(c.source)
        if PRIORITY.index(c.kind) < PRIORITY.index(cl.kind):
            cl.kind = c.kind

    # Rule 2: declared aliases.
    for m in ALIAS_RE.finditer(text):
        full, short = norm_value(m.group(1)), norm_value(m.group(2))
        a = next((k for k in order if k.split(":", 1)[1] == full or k.split(":", 1)[1].endswith(" " + full)), None)
        b = next((k for k in order if k.split(":", 1)[1] == short), None)
        if a and b and a != b:
            _merge(by_key, order, a, b)

    # Rule 3: subset names with the same head word.
    for kind in ("ORG", "PLACE", "OTHER"):
        keys = [k for k in order if by_key[k].kind == kind]
        keys.sort(key=lambda k: len(k), reverse=True)
        for i, long_k in enumerate(keys):
            if long_k not in by_key:
                continue
            lw = long_k.split(":", 1)[1].split()
            for short_k in keys[i + 1:]:
                if short_k not in by_key or short_k == long_k:
                    continue
                sw = short_k.split(":", 1)[1].split()
                if len(sw) >= 2 and sw[-1] == lw[-1] and set(sw) < set(lw):
                    _merge(by_key, order, long_k, short_k)

    clusters = [by_key[k] for k in order if k in by_key]

    # Verbatim propagation: every other occurrence of a surface form is a mention too.
    taken = {i for cl in clusters for m in cl.mentions for i in range(m.start, m.end)}
    for cl in clusters:
        for surface in sorted(set(cl.texts(text)), key=len, reverse=True):
            if len(surface) < 3:
                continue
            for s, e in find_all(text, surface):
                if not released.is_free(s, e) or any(i in taken for i in range(s, e)):
                    continue
                cl.mentions.append(Candidate(s, e, cl.kind, "coref"))
                taken |= set(range(s, e))
        cl.mentions.sort(key=lambda m: m.start)
    for i, cl in enumerate(clusters, 1):
        cl.cid = f"c{i}"
    return clusters


def _merge(by_key, order, keep: str, drop: str) -> None:
    a, b = by_key[keep], by_key.pop(drop)
    a.mentions.extend(b.mentions)
    a.sources |= b.sources
    order.remove(drop)
