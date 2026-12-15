"""Do the units of each set fire together, prompt by prompt? Statistics on the saved activations. CPU only.

Measure A, correlation: Spearman over the harmful prompts, for every pair of units (Pearson on average ranks).
- Within a set: the mean over all pairs inside the set.
- Between two sets: the mean over pairs with one unit in each, leaving out units that are in both sets.
- Intervals: 95% over bootstrap resamples of the prompts, ranked again each time.

Measure B, co-firing: a unit fires on a prompt when its oriented activation is at or past its threshold.
- The count of units of a group firing at once, per prompt, and the share of prompts with at least 80% of them firing.
- Null: the same, after shuffling the prompts separately for each unit. Every unit keeps its firing rate and no unit
  is tied to another. Example: units that fire on 9 prompts in 10 give a count near 9 of 10 even when shuffled.

Groups (see `cofiring`): `set{i}`, `matched{i}`, and `random`, cut into blocks of the same size as the sets.
"""

import json
import math
from collections import defaultdict
from itertools import combinations
from typing import NamedTuple

import torch
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor

from .cofiring import SETS, CofiringConfig, Collected, load_collected

Correlations = Float[Tensor, "unit unit"]
Rows = Tensor
"""Indices into the saved columns."""
AT_LEAST = 0.8
"""The share of a group that must fire for a prompt to count as co-firing: 8 of 10, 80 of 100."""
LOW, HIGH = 0.025, 0.975


class Estimate(BaseModel):
    value: float
    low: float
    high: float


class Plan(NamedTuple):
    """Which saved columns make up each group and pair of sets, at one size."""

    groups: dict[str, Rows]
    pairs: dict[tuple[int, int], tuple[Rows, Rows]]
    shared: dict[tuple[int, int], int]
    """Units in both sets of a pair. They are left out of `pairs`."""


def average_ranks(x: Float[Tensor, "prompt unit"]) -> Float[Tensor, "prompt unit"]:
    """Each column's ranks from 1, ties sharing the mean of their ranks. Example: [5, 7, 7, 9] gives [1, 2.5, 2.5, 4]."""
    n = len(x)
    ordered, order = x.sort(0)
    position = torch.arange(n).unsqueeze(1).expand_as(x)
    starts = torch.ones_like(x, dtype=torch.bool)
    starts[1:] = ordered[1:] != ordered[:-1]
    ends = torch.ones_like(starts)
    ends[:-1] = starts[1:]
    first = position.where(starts, 0).cummax(0).values
    last = position.where(ends, n).flip(0).cummin(0).values.flip(0)
    ranks = torch.empty_like(x, dtype=torch.float64)
    ranks.scatter_(0, order, (first + last).double() / 2 + 1)
    return ranks


def spearman(x: Float[Tensor, "prompt unit"]) -> Correlations:
    """The correlation of every pair of columns. A column that never changes has no rank order: its row and column are NaN."""
    ranks = average_ranks(x.double())
    ranks = ranks - ranks.mean(0)
    unit = ranks / ranks.norm(dim=0)
    return unit.T @ unit


def pair_mean(C: Correlations, rows_a: Rows, rows_b: Rows) -> float:
    """The mean over every a in `rows_a` and b in `rows_b`. NaN pairs (a constant unit) are left out."""
    return float(C[rows_a][:, rows_b].nanmean())


def within_mean(C: Correlations, rows: Rows) -> float:
    """The mean over every pair of distinct units of one group."""
    block = C[rows][:, rows]
    above = torch.triu(torch.ones_like(block, dtype=torch.bool), diagonal=1)
    return float(block[above].nanmean())


def make_plan(collected: Collected, k: int, set_size: int) -> Plan:
    """The first k units of each set and matched control, the random units in blocks of k, and the pairs of sets."""
    where = defaultdict(list)
    for column, r in enumerate(collected.rows):
        where[r.group].append(column)
    first = {g: torch.tensor(columns[:k]) for g, columns in where.items() if g != "random"}
    blocks = {f"random{b}": torch.tensor(where["random"][b * k : (b + 1) * k]) for b in range(set_size // k)}
    pairs, shared = {}, {}
    for i, j in combinations(range(SETS), 2):
        units = {s: {collected.rows[c].unit: c for c in first[f"set{s}"].tolist()} for s in (i, j)}
        both = units[i].keys() & units[j].keys()
        pairs[i, j] = tuple(torch.tensor([c for u, c in units[s].items() if u not in both]) for s in (i, j))
        shared[i, j] = len(both)
    return Plan(first | blocks, pairs, shared)


def summaries(C: Correlations, plan: Plan) -> dict[str, float]:
    """Every mean the report needs, from one correlation matrix: within, between, difference, matched, excess, random."""
    out = {f"within/{g}": within_mean(C, rows) for g, rows in plan.groups.items()}
    for (i, j), (rows_i, rows_j) in plan.pairs.items():
        out[f"between/{i}/{j}"] = out[f"between/{j}/{i}"] = pair_mean(C, rows_i, rows_j)
    for i in range(SETS):
        out[f"between/set{i}"] = sum(out[f"between/{i}/{j}"] for j in range(SETS) if j != i) / (SETS - 1)
        out[f"difference/set{i}"] = out[f"within/set{i}"] - out[f"between/set{i}"]
        out[f"matched/set{i}"] = out[f"within/matched{i}"]
        out[f"excess/set{i}"] = out[f"within/set{i}"] - out[f"within/matched{i}"]
    blocks = [v for g, v in out.items() if g.startswith("within/random")]
    out["random"] = sum(blocks) / len(blocks)
    return out


def bootstrap_summaries(
    activations: Float[Tensor, "prompt unit"], plans: dict[int, Plan], reps: int, seed: int
) -> tuple[dict[int, dict[str, float]], dict[int, dict[str, Estimate]]]:
    """Each size's summaries on the data, and with 95% intervals over `reps` resamples of the prompts."""
    point = {k: summaries(spearman(activations), plan) for k, plan in plans.items()}
    draws = {k: defaultdict(list) for k in plans}
    generator = torch.Generator().manual_seed(seed)
    for _ in range(reps):
        resample = torch.randint(len(activations), (len(activations),), generator=generator)
        C = spearman(activations[resample])
        for k, plan in plans.items():
            for name, value in summaries(C, plan).items():
                draws[k][name].append(value)
    quantiles = torch.tensor([LOW, HIGH], dtype=torch.float64)
    estimates = {}
    for k in plans:
        estimates[k] = {}
        for name, values in draws[k].items():
            low, high = torch.tensor(values, dtype=torch.float64).nanquantile(quantiles).tolist()
            estimates[k][name] = Estimate(value=point[k][name], low=low, high=high)
    return point, estimates


def shuffled_per_unit(fired: Float[Tensor, "prompt unit"], shuffles: int, generator: torch.Generator) -> Tensor:
    """[shuffle, prompt, unit]: the prompts reordered separately for each unit, so every unit's firing rate is kept."""
    n, units = fired.shape
    order = torch.rand(shuffles, n, units, generator=generator).argsort(1)
    return fired.expand(shuffles, n, units).gather(1, order)


class Cofiring(BaseModel):
    k: int
    needed: int
    """Units that must fire at once for a prompt to count: 80% of k."""
    rate_mean: float
    """Mean over the group's units of the share of prompts they fire on."""
    rate_min: float
    mean_count: float
    shuffled_mean_count: float
    histogram: list[float]
    """Share of prompts with 0, 1, ..., k units firing at once."""
    shuffled_histogram: list[float]
    share: float
    """Share of prompts with at least `needed` units firing at once."""
    shuffled_share: Estimate
    """Mean over shuffles, with the 2.5% and 97.5% quantiles."""
    p_value: float
    """Share of shuffles with at least the observed `share`."""
    variance: float
    shuffled_variance: Estimate
    variance_ratio: float | None
    """None when the shuffled variance is 0, as when every unit fires on every prompt."""


def histogram(counts: Tensor, k: int) -> list[float]:
    """The share of the last dimension's entries at each count 0..k, averaged over the leading dimensions."""
    return [float((counts == c).double().mean()) for c in range(k + 1)]


def cofiring(fired: Float[Tensor, "prompt unit"], shuffles: int, generator: torch.Generator) -> Cofiring:
    """Co-firing of one group: `fired` is [prompt, unit] of 0 and 1."""
    n, k = fired.shape
    needed = math.ceil(AT_LEAST * k)
    counts = fired.sum(1)
    null = shuffled_per_unit(fired, shuffles, generator).sum(2)
    share = float((counts >= needed).double().mean())
    null_share = (null >= needed).double().mean(1)
    null_var = null.double().var(1)
    low_share, high_share = null_share.quantile(torch.tensor([LOW, HIGH], dtype=torch.float64)).tolist()
    low_var, high_var = null_var.quantile(torch.tensor([LOW, HIGH], dtype=torch.float64)).tolist()
    variance = float(counts.double().var())
    return Cofiring(
        k=k,
        needed=needed,
        rate_mean=float(fired.double().mean()),
        rate_min=float(fired.double().mean(0).min()),
        mean_count=float(counts.double().mean()),
        shuffled_mean_count=float(null.double().mean()),
        histogram=histogram(counts, k),
        shuffled_histogram=histogram(null, k),
        share=share,
        shuffled_share=Estimate(value=float(null_share.mean()), low=low_share, high=high_share),
        p_value=float((null_share >= share).double().mean()),
        variance=variance,
        shuffled_variance=Estimate(value=float(null_var.mean()), low=low_var, high=high_var),
        variance_ratio=variance / float(null_var.mean()) if null_var.mean() > 0 else None,
    )


def average_of(results: list[Cofiring]) -> Cofiring:
    """The mean of several results of the same size, field by field. For the random blocks."""
    dumps = [r.model_dump() for r in results]

    def mean(values: list):
        if isinstance(values[0], dict):
            return {name: mean([v[name] for v in values]) for name in values[0]}
        if values[0] is None:
            return None
        if isinstance(values[0], list):
            return [mean(column) for column in zip(*values, strict=True)]
        return sum(values) / len(values)

    return Cofiring.model_validate(mean(dumps))


def group_cofiring(fired: Float[Tensor, "prompt unit"], plan: Plan, shuffles: int, seed: int) -> dict[str, Cofiring]:
    """Co-firing of every set and matched control, and the mean over the random blocks as `random`."""
    generator = torch.Generator().manual_seed(seed)
    by_group = {g: cofiring(fired[:, rows], shuffles, generator) for g, rows in plan.groups.items()}
    random = [r for g, r in by_group.items() if g.startswith("random")]
    return {**{g: r for g, r in by_group.items() if not g.startswith("random")}, "random": average_of(random)}


def matching_quality(collected: Collected, k: int) -> dict[str, dict[str, float]]:
    """Per set: the mean and largest gap between a unit's standardized shift and its match's, and the mean of each."""
    out = {}
    for i in range(SETS):
        sets = [r for r in collected.rows if r.group == f"set{i}"][:k]
        matched = [r for r in collected.rows if r.group == f"matched{i}"][:k]
        gaps = [abs(m.z - m.partner_z) for m in matched]
        out[f"set{i}"] = {
            "mean_gap": sum(gaps) / k,
            "max_gap": max(gaps),
            "mean_abs_z_set": sum(abs(r.z) for r in sets) / k,
            "mean_abs_z_matched": sum(abs(r.z) for r in matched) / k,
        }
    return out


def report(
    collected: Collected,
    k: int,
    point: dict[str, float],
    estimates: dict[str, Estimate],
    plan: Plan,
    fired: Tensor,
    cfg: CofiringConfig,
) -> dict:
    names = [f"set{i}" for i in range(SETS)]
    matrix = [[point[f"within/set{i}"] if i == j else point[f"between/{i}/{j}"] for j in range(SETS)] for i in range(SETS)]
    shared = [[plan.shared[min(i, j), max(i, j)] if i != j else k for j in range(SETS)] for i in range(SETS)]
    return {
        "matrix": matrix,
        "shared": shared,
        **{
            part: {n: estimates[f"{part}/{n}"] for n in names}
            for part in ("within", "between", "difference", "matched", "excess")
        },
        "random": estimates["random"],
        "cofiring": group_cofiring(fired, plan, cfg.shuffles, cfg.seed),
        "matching": matching_quality(collected, k),
    }


def run_stats(cfg: CofiringConfig) -> None:
    collected = load_collected(cfg.out_dir)
    plans = {k: make_plan(collected, k, cfg.set_size) for k in cfg.sizes}
    point, estimates = bootstrap_summaries(collected.activations, plans, cfg.bootstrap, cfg.seed)
    fired = (collected.activations >= collected.thresholds).float()
    constant = int((collected.activations.std(0) == 0).sum())
    result = {
        "prompts": len(collected.activations),
        "bootstrap": cfg.bootstrap,
        "shuffles": cfg.shuffles,
        "fire_quantile": cfg.fire_quantile,
        "constant_units": constant,
        "sign_disagreements": sign_disagreements(collected),
        **{f"top{k}": report(collected, k, point[k], estimates[k], plans[k], fired, cfg) for k in cfg.sizes},
    }
    path = cfg.out_dir / "results.json"
    path.write_text(json.dumps(result, default=lambda m: m.model_dump(), indent=1) + "\n")
    print(f"[stats] {path}", flush=True)


def sign_disagreements(collected: Collected) -> dict[str, int]:
    """Per set, units whose shift when the set was found has the opposite sign to their shift on the intact model."""
    return {f"set{i}": sum(r.shift * r.z < 0 for r in collected.rows if r.group == f"set{i}") for i in range(SETS)}
