"""Candidate quasi-identifier spans left in the text after substitution.

Two sources:
  * entity spans the substitution layer already computed (here spaCy's, cached), for
    labels it does not replace: places, organisations, groups, amounts, counts...
  * stdlib detectors for what NER misses: capitalised place/organisation names,
    money and measures, ages, occupations, kinship and demographic terms, and rare
    content words (corpus rarity) that tend to describe a unique event.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .lexicon import CURRENCIES, DEMOGRAPHIC, KINSHIP, MONTH_RE, OCCUPATIONS, ORG_HEADS, PLACE_WORDS
from .population import Population
from .release import Released
from .text import fold, trim

SPACY_KIND = {
    "GPE": "PLACE", "LOC": "PLACE", "FAC": "PLACE", "ORG": "ORG", "NORP": "DEM", "LANGUAGE": "DEM",
    "MONEY": "MONEY", "QUANTITY": "QUANTITY", "PERCENT": "QUANTITY", "CARDINAL": "NUMBER",
    "ORDINAL": "NUMBER", "DATE": "DATE", "TIME": "DATE", "PERSON": "PERSON", "EVENT": "OTHER",
    "PRODUCT": "OTHER", "WORK_OF_ART": "OTHER", "LAW": "LAW",
}
KINDS = ["PLACE", "ORG", "PERSON", "DEM", "OCCUPATION", "KIN", "MONEY", "QUANTITY", "NUMBER", "DATE",
         "EVENT", "OTHER", "LAW", "CODE"]

_CUR = "|".join(sorted((re.escape(c) for c in CURRENCIES), key=len, reverse=True))
_NUM = r"\d{1,3}(?:[,.\s]\d{3})*(?:[.,]\d+)?"
MONEY_RE = re.compile(rf"(?:\b(?:{_CUR})\s?{_NUM}(?:\s(?:million|billion))?)|(?:\b{_NUM}(?:\s(?:million|billion))?\s(?:{_CUR})\b)")
MEASURE_RE = re.compile(
    rf"\b{_NUM}\s?(?:sq\.\s?m|square metres|m2|hectares?|ha|km|kilometres|metres|m|cm|kg|grams|mph|km/h|%|per cent|percent)(?!\w)"
)
AGE_RE = re.compile(r"\b(?:aged\s+\w+(?:-\w+)?|\d{1,3}-year-old|\w+-year-old|\d{1,3}\s+years\s+old)\b")
DAYCOUNT_RE = re.compile(rf"\b(?:the\s+)?\w+(?:-\w+)?\s+day\s+of\s+(?:his|her|their|the)\s+\w+|\b\d{{1,2}}\s+(?:{MONTH_RE})\b(?!\s+\d)")
PROPN_RE = re.compile(r"(?<![\w’'])(?:[A-ZÇĞİÖŞÜÂÎÛŁŚŻŹĆŃÓĘĄ][\w’'\-]+)(?:\s+(?:of|de|del|di|von|van|upon|on|-)?\s*[A-ZÇĞİÖŞÜÂÎÛŁŚŻŹĆŃÓĘĄ][\w’'\-]+){0,5}")
SECTION_RE = re.compile(r"^(PROCEDURE|THE FACTS|THE CIRCUMSTANCES OF THE CASE|RELEVANT DOMESTIC LAW.*|THE LAW|AS TO THE FACTS|.*DOMESTIC LAW AND PRACTICE.*)\s*$", re.M)


@dataclass
class Candidate:
    start: int
    end: int
    kind: str
    source: str      # "ner:GPE", "regex:money", "lex:occupation", "rare", ...

    @property
    def span(self):
        return (self.start, self.end)


def sections(text: str) -> list[tuple[int, str]]:
    out = [(0, "PROCEDURE")]
    for m in SECTION_RE.finditer(text):
        name = m.group(1)
        key = "LAW" if "LAW" in name else ("FACTS" if "FACT" in name or "CIRCUM" in name else "PROCEDURE")
        out.append((m.start(), key))
    return out


def section_at(secs: list[tuple[int, str]], pos: int) -> str:
    cur = "PROCEDURE"
    for start, name in secs:
        if start <= pos:
            cur = name
    return cur


def _lex_spans(text: str, words: set[str], kind: str, source: str):
    """Lexicon phrases plus up to two preceding lowercase modifiers ('consultant psychiatrist')."""
    for w in sorted(words, key=len, reverse=True):
        for m in re.finditer(r"(?<![\w-])" + re.escape(w) + r"s?(?![\w-])", text, flags=re.I):
            s = m.start()
            pre = re.search(r"((?:[a-z][a-z\-]+\s){1,2})$", text[max(0, s - 40):s])
            if pre:
                mods = pre.group(1).split()
                keep = [x for x in mods if x not in {"the", "a", "an", "his", "her", "their", "of", "and",
                                                     "as", "was", "is", "were", "to", "by", "with", "for",
                                                     "in", "on", "at", "from", "that", "who", "had", "been"}]
                if keep and len(keep) == len(mods):
                    s -= len(pre.group(1))
            yield Candidate(s, m.end(), kind, source)


def generate(text: str, released: Released, ner: list[tuple[int, int, str]], pop: Population,
             lexicon: dict[str, set[str]] | None = None) -> list[Candidate]:
    lexicon = lexicon or {}
    cands: list[Candidate] = []
    for s, e, label in ner:
        kind = SPACY_KIND.get(label)
        if kind:
            s, e = trim(text, s, e)
            if e > s:
                cands.append(Candidate(s, e, kind, f"ner:{label}"))
    for m in MONEY_RE.finditer(text):
        cands.append(Candidate(m.start(), m.end(), "MONEY", "regex:money"))
    for m in MEASURE_RE.finditer(text):
        cands.append(Candidate(m.start(), m.end(), "QUANTITY", "regex:measure"))
    for m in AGE_RE.finditer(text):
        cands.append(Candidate(m.start(), m.end(), "NUMBER", "regex:age"))
    for m in DAYCOUNT_RE.finditer(text):
        cands.append(Candidate(m.start(), m.end(), "DATE", "regex:partial-date"))
    for m in PROPN_RE.finditer(text):
        s, e = m.start(), m.end()
        words = text[s:e].split()
        last = fold(words[-1].strip("’'"))
        if last in ORG_HEADS:
            kind = "ORG"
        else:
            before = text[max(0, s - 25):s].lower()
            after = text[e:e + 20].lower()
            if re.search(r"\b(in|at|near|from|village of|town of|city of|province of|district of)\s+$", before) \
                    or re.match(r"\s+(" + "|".join(PLACE_WORDS) + r")\b", after):
                kind = "PLACE"
            elif len(words) == 1 and (s == 0 or text[s - 2:s].strip() in {".", ""} or text[s - 1] == "\n"):
                continue  # a lone capitalised word at a sentence start is usually not a name
            else:
                kind = "OTHER"
        cands.append(Candidate(s, e, kind, "propn"))
    occ = OCCUPATIONS | lexicon.get("OCCUPATION", set())
    for c in _lex_spans(text, occ, "OCCUPATION", "lex:occupation"):
        cands.append(c)
    for c in _lex_spans(text, KINSHIP, "KIN", "lex:kinship"):
        cands.append(c)
    for c in _lex_spans(text, DEMOGRAPHIC | lexicon.get("DEM", set()), "DEM", "lex:demographic"):
        cands.append(c)
    for c in _lex_spans(text, lexicon.get("EVENT", set()), "EVENT", "lex:event"):
        cands.append(c)
    # Rare content words: lowercase words found in at most 2 documents of the population.
    for m in re.finditer(r"(?<![\w’'-])[a-z][a-z\-]{5,}(?![\w’'-])", text):
        if pop.token_df(m.group()) <= 2:
            cands.append(Candidate(m.start(), m.end(), "EVENT", "rare"))

    # Drop candidates that touch text the substitution layer already replaced, then keep
    # the longest of any overlapping group (an organisation name swallows its town).
    free = [c for c in cands if released.is_free(c.start, c.end) and c.end > c.start]
    free.sort(key=lambda c: (-(c.end - c.start), c.start))
    taken: list[Candidate] = []
    occupied: set[int] = set()
    for c in free:
        rng = set(range(c.start, c.end))
        if rng & occupied:
            continue
        taken.append(c)
        occupied |= rng
    return sorted(taken, key=lambda c: c.start)
