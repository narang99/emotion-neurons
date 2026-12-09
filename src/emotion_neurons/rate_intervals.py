"""Intervals for the share of prompts that a judge labels one way.

- Wilson: a 95% interval for one share.
- Paired bootstrap: the same prompts get an outcome under each of two conditions, so prompts are resampled together.
  - A difference is the share under `a` minus the share under `b`.
"""

import math
import random

Z = 1.96
Outcomes = list[bool]


def wilson(hits: int, n: int) -> tuple[float, float]:
    p = hits / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return round(100 * (centre - half), 1), round(100 * (centre + half), 1)


def rate(hits: int, n: int) -> dict:
    low, high = wilson(hits, n)
    return {"percent": round(100 * hits / n, 1), "low": low, "high": high, "count": hits, "n": n}


def paired_difference(a: Outcomes, b: Outcomes, draws: int, seed: int) -> dict:
    """Percentage points, with the 95% interval of the resampled difference."""
    generator = random.Random(seed)
    n = len(a)
    gaps = []
    for _ in range(draws):
        rows = [generator.randrange(n) for _ in range(n)]
        gaps.append(sum(a[i] - b[i] for i in rows) / n)
    gaps.sort()
    return {
        "points": round(100 * (sum(a) - sum(b)) / n, 1),
        "low": round(100 * gaps[int(0.025 * draws)], 1),
        "high": round(100 * gaps[int(0.975 * draws) - 1], 1),
    }
