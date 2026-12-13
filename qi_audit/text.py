"""Small text helpers shared by every module."""
from __future__ import annotations

import re
import unicodedata

WORD = re.compile(r"\w+(?:[’'-]\w+)*")
ARTICLES = {"the", "a", "an", "this", "that", "his", "her", "their", "its", "of"}
TITLES = {"mr", "mrs", "ms", "miss", "dr", "prof", "judge", "justice", "lord", "lady", "sir", "mr.", "mrs.", "ms.", "dr."}


def fold(s: str) -> str:
    """Lowercase and strip accents so that 'İzmir' and 'izmir' meet."""
    s = unicodedata.normalize("NFKD", s.replace("İ", "I").replace("ı", "i"))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def tokens(s: str) -> list[str]:
    return [fold(m.group()) for m in WORD.finditer(s)]


def norm_value(s: str) -> str:
    """Canonical form of a span value: folded tokens without leading articles/titles."""
    toks = tokens(s)
    while toks and (toks[0] in ARTICLES or toks[0] in TITLES):
        toks = toks[1:]
    return " ".join(toks)


def find_all(text: str, surface: str) -> list[tuple[int, int]]:
    """Every whole-word occurrence of `surface` in `text` (case-sensitive on purpose:
    'Court' the institution is not 'court' the common noun)."""
    if not surface.strip():
        return []
    pat = r"(?<!\w)" + re.escape(surface) + r"(?!\w)"
    return [(m.start(), m.end()) for m in re.finditer(pat, text)]


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def merge_spans(spans) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def trim(text: str, s: int, e: int) -> tuple[int, int]:
    """Drop surrounding whitespace, punctuation and a leading article from a span."""
    while s < e and (text[s].isspace() or text[s] in "“”\"'(),.;:"):
        s += 1
    while e > s and (text[e - 1].isspace() or text[e - 1] in "“”\"'(),;:"):
        e -= 1
    m = re.match(r"(?i)(the|a|an)\s+", text[s:e])
    if m and e - s > m.end():
        s += m.end()
    return s, e
