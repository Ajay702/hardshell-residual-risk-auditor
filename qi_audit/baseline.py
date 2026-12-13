"""Stand-in substitution as Hardshell's public pages describe it: names, identifiers
and dates are replaced with consistent stand-ins before text leaves for the model
provider. Detection here is regex plus spaCy en_core_web_md entities (cached by
tools/spacy_ner.py); dates are shifted by a fixed offset.

This is an approximation of the documented behaviour, not Hardshell's code.
"""
from __future__ import annotations

import datetime as dt
import re

from .lexicon import MONTH_RE, MONTHS
from .release import Edit, Released
from .text import merge_spans, norm_value, tokens, trim

DATE_SHIFT_DAYS = 400

CODE_RE = re.compile(
    r"(?<![\w/])(?:[A-Z]{1,3}\.?\s?)?\d{1,7}(?:\s?[/\-]\s?[A-Z]?\d{1,7})+(?![\w/])"  # 36110/97, E.1999/123
    r"|(?<!\w)\d{6,}(?!\w)"                                                            # long numbers
    r"|(?<=\bno\. )\d{3,7}(?!\w)|(?<=\bnos\. )\d{3,7}(?!\w)"
)
TITLE_NAME_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Dr|Judge|Lord|Lady|Sir)\.?\s+(?:[A-Z]\.\s?)*(?:[A-Z][\w’'\-]+)(?:\s+[A-Z][\w’'\-]+){0,3}"
)
FULL_DATE_RE = re.compile(rf"\b(\d{{1,2}})\s+({MONTH_RE})\s+((?:19|20)\d\d)\b")
MONTH_YEAR_RE = re.compile(rf"\b({MONTH_RE})\s+((?:19|20)\d\d)\b")
YEAR_RE = re.compile(r"(?<![\w/.,])((?:19|20)\d\d)(?![\w/])")
DATE_HINT = re.compile(rf"(?:19|20)\d\d|{MONTH_RE}")


def shift_dates(s: str, days: int = DATE_SHIFT_DAYS) -> str:
    """Shift every date written inside `s` by a fixed number of days."""
    def full(m):
        try:
            d = dt.date(int(m.group(3)), MONTHS.index(m.group(2)) + 1, int(m.group(1)))
        except ValueError:
            return m.group(0)
        d += dt.timedelta(days=days)
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"

    def month_year(m):
        d = dt.date(int(m.group(2)), MONTHS.index(m.group(1)) + 1, 15) + dt.timedelta(days=days)
        return f"{MONTHS[d.month - 1]} {d.year}"

    out = FULL_DATE_RE.sub(full, s)
    if out == s:
        out = MONTH_YEAR_RE.sub(month_year, s)
    if out == s:
        out = YEAR_RE.sub(lambda m: str(int(m.group(1)) + round(days / 365)), s)
    return out


class StandIns:
    """Consistent stand-ins per entity value, as a substitution layer would keep them."""

    def __init__(self):
        self.people: dict[str, str] = {}
        self.codes: dict[str, str] = {}

    def person(self, surface: str) -> str:
        toks = tokens(surface)
        key = toks[-1] if toks else surface
        if key not in self.people:
            self.people[key] = f"Person {len(self.people) + 1}"
        return self.people[key]

    def code(self, surface: str) -> str:
        key = norm_value(surface)
        if key not in self.codes:
            self.codes[key] = f"REF-{len(self.codes) + 1:04d}"
        return self.codes[key]


def detect(text: str, ner: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Spans the substitution layer would replace: (start, end, kind)."""
    found: list[tuple[int, int, str]] = []
    for m in CODE_RE.finditer(text):
        found.append((m.start(), m.end(), "CODE"))
    for m in TITLE_NAME_RE.finditer(text):
        found.append((m.start(), m.end(), "PERSON"))
    for s, e, label in ner:
        if label == "PERSON":
            s, e = trim(text, s, e)
            if e > s and any(c.isalpha() for c in text[s:e]):
                found.append((s, e, "PERSON"))
        elif label in ("DATE", "TIME") and DATE_HINT.search(text[s:e]):
            found.append((*trim(text, s, e), "DATE"))
    for rx in (FULL_DATE_RE, MONTH_YEAR_RE, YEAR_RE):
        for m in rx.finditer(text):
            found.append((m.start(), m.end(), "DATE"))
    # Resolve overlaps: merge each overlapping group, keep the kind of its longest member.
    found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    groups: list[list] = []
    for s, e, k in found:
        if groups and s < groups[-1][1]:
            g = groups[-1]
            if e - s > g[3]:
                g[2], g[3] = k, e - s
            g[1] = max(g[1], e)
        else:
            groups.append([s, e, k, e - s])
    return [(s, e, k) for s, e, k, _ in groups]


def substitute(text: str, ner: list[tuple[int, int, str]]) -> Released:
    rel = Released(text)
    stand = StandIns()
    for s, e, kind in detect(text, ner):
        surface = text[s:e]
        if kind == "PERSON":
            rep = stand.person(surface)
        elif kind == "CODE":
            rep = stand.code(surface)
        else:
            rep = shift_dates(surface)
            if rep == surface:
                rep = "[date]"
        rel.add(Edit(s, e, rep, "baseline", kind))
    return rel


def masked_spans(rel: Released) -> list[tuple[int, int]]:
    return merge_spans(e for e in rel.spans)
