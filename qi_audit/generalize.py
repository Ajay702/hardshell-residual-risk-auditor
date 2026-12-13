"""Generalisation hierarchies: the ladder of ever-coarser replacements for a span.

Each rung is (level, replacement, probe). `probe` says how identifying the rung still
is: a string whose document frequency is looked up in the population, or a number
of bits. The last rung always suppresses the value outright.

  date    12 May           -> May              -> [date]
  place   Sinop            -> a place in Turkey -> [place]
  org     Sinop Assize Court -> Assize Court   -> [organisation]
  money   SEK 775,000      -> SEK 500,000-1,000,000 -> [amount]
  age     aged 45          -> aged 40-49       -> [age]
  job     consultant psychiatrist -> health professional -> [occupation]
"""
from __future__ import annotations

import math
import re

from .lexicon import COUNTRIES, CURRENCIES, MONTH_RE, ORG_HEADS, WORLD
from .population import Population
from .text import fold, tokens

Rung = tuple[str, str, object]

HEALTH = {"doctor", "nurse", "psychiatrist", "surgeon", "midwife", "pharmacist", "dentist", "physician",
          "psychologist", "paediatrician", "gynaecologist", "consultant"}
LAW_JOBS = {"lawyer", "notary", "bailiff", "barrister", "solicitor", "advocate", "magistrate", "prosecutor"}
SECURITY = {"police", "officer", "soldier", "gendarme", "sergeant", "captain", "colonel", "lieutenant",
            "commander", "conscript", "guard", "private", "naval", "army", "military"}
EDU = {"teacher", "school-teacher", "professor", "lecturer", "headmaster", "student", "pupil"}

WORDS_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
             "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def _number(s: str) -> float | None:
    m = re.search(r"\d[\d,.\s]*\d|\d", s)
    if m:
        raw = re.sub(r"[\s,]", "", m.group())
        if raw.count(".") > 1 or (raw.count(".") == 1 and len(raw.split(".")[1]) == 3):
            raw = raw.replace(".", "")
        try:
            v = float(raw)
        except ValueError:
            return None
        if re.search(r"\bmillion\b", s):
            v *= 1e6
        return v
    for w in tokens(s):
        for part in w.split("-"):
            if part in WORDS_NUM:
                return float(WORDS_NUM[part])
    return None


def _fmt(v: float) -> str:
    return f"{int(v):,}"


def band(v: float) -> tuple[float, float]:
    """1-2-5 style band around a positive value: 775,000 -> (500,000, 1,000,000)."""
    if v <= 0:
        return (0, 1)
    mag = 10 ** math.floor(math.log10(v))
    for lo, hi in ((1, 2), (2, 5), (5, 10)):
        if v < hi * mag:
            return (lo * mag, hi * mag)
    return (mag, 10 * mag)


def doc_country(text: str) -> str | None:
    m = re.search(r"against the (?:Republic of |Kingdom of |Federal Republic of |Principality of |Grand Duchy of )?"
                  r"(United Kingdom|[A-Z][a-z]+(?: [A-Z][a-z]+)?)", text)
    if m and m.group(1) in COUNTRIES:
        return m.group(1)
    best, n = None, 0
    for c in COUNTRIES:
        k = text.count(c)
        if k > n:
            best, n = c, k
    return best


def ladder(kind: str, surface: str, pop: Population, country: str | None) -> list[Rung]:
    low = fold(surface)
    if kind == "DATE":
        m = re.search(MONTH_RE, surface)
        if m and not re.fullmatch(MONTH_RE, surface.strip()):
            return [("month", m.group(), m.group()), ("suppressed", "[date]", 0.0)]
        return [("suppressed", "[date]", 0.0)]
    if kind == "PLACE":
        is_country = any(fold(c) == low for c in COUNTRIES) or any(fold(w) == low for w in WORLD)
        home = pop.home_country(surface) if hasattr(pop, "home_country") else None
        if country and not is_country and home == country:
            return [("region", f"a place in {country}", country), ("suppressed", "[place]", 0.0)]
        return [("suppressed", "[place]", 0.0)]
    if kind == "ORG":
        words = surface.split()
        # Keep the longest tail of ordinary words: 'Erzincan Martial Law Court' -> 'Martial Law Court'.
        tail: list[str] = []
        for w in reversed(words):
            core = w.strip("’'(),")
            if fold(core) in ORG_HEADS or core[:1].islower() or (hasattr(pop, "is_ordinary") and pop.is_ordinary(core)):
                tail.insert(0, w)
            else:
                break
        while tail and tail[0][:1].islower():
            tail = tail[1:]
        rungs: list[Rung] = []
        if tail and len(tail) < len(words):
            g = " ".join(tail)
            rungs.append(("type", g, g))
        return rungs + [("suppressed", "[organisation]", 0.0)]
    if kind in ("MONEY", "QUANTITY", "NUMBER"):
        v = _number(surface)
        if v is not None and v >= 10:
            lo, hi = band(v)
            unit = ""
            cur = next((c for c in sorted(CURRENCIES, key=len, reverse=True)
                        if re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", surface)), None)
            if kind == "MONEY" and cur:
                unit = cur + " "
            label = f"{unit}{_fmt(lo)}–{_fmt(hi)}"
            if re.search(r"aged|year-old|years old", low):
                label = f"aged {int(v // 10 * 10)}–{int(v // 10 * 10 + 9)}"
            elif kind == "QUANTITY":
                tail = re.sub(r"^[\d,.\s]+", "", surface).strip()
                label = f"{_fmt(lo)}–{_fmt(hi)} {tail}".strip()
            probe = (cur or "") if kind == "MONEY" else 2.0
            return [("band", label, probe or 2.0), ("suppressed", f"[{kind.lower() if kind != 'MONEY' else 'amount'}]", 0.0)]
        if re.search(r"aged|year-old|years old", low):
            return [("suppressed", "[age]", 0.0)]
        return [("suppressed", "[number]", 0.0)]
    if kind == "OCCUPATION":
        toks = set(tokens(surface))
        for group, cat in ((HEALTH, "health professional"), (LAW_JOBS, "legal professional"),
                           (SECURITY, "member of the security forces"), (EDU, "person in education")):
            if toks & group:
                return [("category", cat, 2.0), ("suppressed", "[occupation]", 0.0)]
        return [("suppressed", "[occupation]", 0.0)]
    if kind == "KIN":
        return [("category", "relative", 1.0), ("suppressed", "[relative]", 0.0)]
    if kind == "DEM":
        return [("suppressed", "[group]", 0.0)]
    if kind == "PERSON":
        return [("suppressed", "[person]", 0.0)]
    return [("suppressed", "[detail]", 0.0)]


def rung_bits(rung: Rung, pop: Population) -> float:
    probe = rung[2]
    if isinstance(probe, (int, float)):
        return float(probe)
    return pop.bits(probe) if probe else 0.0
