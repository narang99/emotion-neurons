"""The behaviour of the summed direction of k units, for growing k, and the smallest k that is enough.

1. Arms (`study.SavedOrder.arm`): top-k (greedy ranks 0 to k - 1), from-offset (ranks offset to offset + k - 1),
   random-k (the control).
2. The direction of a set is the sum of its units' parts (`decompose.summed_direction`). The behaviour's intervention
   applies it, e.g. projects it out of the stream for refusal.
3. Effect of an intervention: its score minus the intact model's score. The full direction r sets the reference.
4. Pick, per share s (e.g. 0.9): the smallest k of the top arm whose effect is at least s times the effect of r.
   - The curve need not be monotone. A pick is the first size that reaches the share, not a size after which the
     share is always reached.
   - Refinement: the grid gives the first grid size that reaches s and the grid size before it. The sizes between them
     are bisected, assuming the curve rises between two neighbouring grid sizes.
"""

from collections.abc import Callable

from pydantic import BaseModel


class SweepPoint(BaseModel):
    arm: str
    k: int
    score: float
    rates: dict[str, float]
    cosine_with_r: float
    norm: float


def effect_share(score: float, intact: float, full: float) -> float:
    return (score - intact) / (full - intact)


def reaches(point: SweepPoint, share: float, intact: float, full: float) -> bool:
    return effect_share(point.score, intact, full) >= share - 1e-9


def first_reaching(points: list[SweepPoint], share: float, intact: float, full: float) -> SweepPoint | None:
    for p in sorted(points, key=lambda p: p.k):
        if reaches(p, share, intact, full):
            return p
    return None


def grid_neighbour_below(points: list[SweepPoint], k: int) -> int:
    below = [p.k for p in points if p.k < k]
    return max(below) if below else 0


def bisect_pick(
    low: int, high: int, evaluate: Callable[[int], SweepPoint], share: float, intact: float, full: float
) -> list[SweepPoint]:
    """Bisects (low, high]: high reaches the share, low does not. Returns every point it evaluated."""
    evaluated = []
    while high - low > 1:
        mid = (low + high) // 2
        point = evaluate(mid)
        evaluated.append(point)
        if reaches(point, share, intact, full):
            high = mid
        else:
            low = mid
    return evaluated


class Pick(BaseModel):
    share: float
    k: int | None
    score: float | None
    effect_share: float | None


def pick(points: list[SweepPoint], share: float, intact: float, full: float) -> Pick:
    p = first_reaching(points, share, intact, full)
    if p is None:
        return Pick(share=share, k=None, score=None, effect_share=None)
    return Pick(share=share, k=p.k, score=p.score, effect_share=effect_share(p.score, intact, full))
