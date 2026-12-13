"""Uncertainty: Wilson score intervals and a percentile bootstrap over documents."""
from __future__ import annotations

import math
import random


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap(ids: list[str], stat, n: int = 2000, seed: int = 3) -> tuple[float, float]:
    """95% percentile interval of stat(sample_of_ids), resampling documents."""
    rng = random.Random(seed)
    vals = sorted(stat([rng.choice(ids) for _ in ids]) for _ in range(n))
    return (vals[int(0.025 * n)], vals[int(0.975 * n) - 1])


def ratio_stat(per_doc: dict[str, tuple[int, int]]):
    """Micro-averaged ratio over a sample of document ids (hits, totals)."""
    def f(sample):
        h = sum(per_doc[i][0] for i in sample)
        t = sum(per_doc[i][1] for i in sample)
        return h / t if t else 0.0
    return f
