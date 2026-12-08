"""Unit sets of equal size that differ in tail depth, with greedy gain held as level as the pool allows. CPU.

    uv run python experiments/refusal-qwen3-tail-depth-clamp/select_units.py

Why: in `refusal-qwen3-hydra-heldout`, ASR rises while deep-tail units join the clamp, and levels off once shallow
units join. Depth and greedy gain fall together there, so that is no causal test. Here depth varies at fixed gain.

- Pool: the 3,000 greedy-ranked units of `refusal-qwen3-sparse-poles/units.safetensors`.
- Depth of a unit: the share of the 128 harmful train prompts whose activation passes an edge of the unit's
  general-text range (p99.9, p99, p97), on the side of its train harmful-minus-harmless shift.
  - Only train prompts and text quantiles are read. The held-out test prompts are never read.
- Gain: the share of |r|^2 the unit rebuilt when the greedy order added it (`units.json`).
- Sets, for N in SIZES:
  - `deep_N`: the first N deep units (share past p99.9 >= DEEP_MIN) in greedy order;
  - `shallow_N`: the N shallow units (share past p99.9 <= SHALLOW_MAX_P999, past p97 >= SHALLOW_MIN_P97) of top gain;
  - `deep_matched_N`: N deep units, a run of neighbours in gain order, whose total gain is closest to `shallow_N`;
  - `random_N`: N units drawn (seed 0) from greedy ranks >= RANDOM_MIN_RANK, where gain is near zero.
- `shallow_all`: every shallow unit. It is the largest gain a shallow set can reach.
- Writes `sets.json` here.
"""

import json
from pathlib import Path

import torch
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor

HERE = Path(__file__).parent
POLES = HERE.parent / "refusal-qwen3-sparse-poles"
SIZES = (30, 50)
DEEP_MIN = 0.5
SHALLOW_MAX_P999 = 0.1
SHALLOW_MIN_P97 = 0.5
RANDOM_MIN_RANK = 2000
EDGES = {"p99.9": 99.9, "p99": 99.0, "p97": 97.0}


def harmful_depth(units: dict[str, Tensor]) -> Float[Tensor, "prompt unit"]:
    """Percentile of each harmful train prompt on the side the unit's shift points to (100 is past every text token)."""
    shift = units["means/harmful"] - units["means/harmless"]
    pct = units["prompts/percentile"][units["prompts/is_harmful"]]
    return torch.where(shift > 0, pct, 100 - pct)


def shares_past(depth: Float[Tensor, "prompt unit"]) -> dict[str, Float[Tensor, " unit"]]:
    return {name: (depth >= edge).float().mean(0) for name, edge in EDGES.items()}


def greedy_gains(rank: Int[Tensor, " unit"]) -> Float[Tensor, " unit"]:
    rows = json.loads((POLES / "units.json").read_text())
    gain = torch.tensor([r["gain"] if r["gain"] is not None else float("nan") for r in rows], dtype=torch.float64)
    assert [r["rank"] for r in rows] == rank.tolist()
    return gain


def closest_gain_window(candidates: Int[Tensor, " c"], gain: Tensor, n: int, target: float) -> Int[Tensor, " n"]:
    ordered = candidates[gain[candidates].argsort()]
    sums = gain[ordered].unfold(0, n, 1).sum(1)
    start = int((sums - target).abs().argmin())
    return ordered[start : start + n]


def describe(rows: Int[Tensor, " k"], units: dict, gain: Tensor, shares: dict) -> dict:
    return {
        "n": len(rows),
        "gain": float(gain[rows].sum()),
        "median_share_past": {name: float(s[rows].median()) for name, s in shares.items()},
        "flat": units["units/flat"][rows].tolist(),
        "rank": units["units/rank"][rows].tolist(),
    }


def main():
    units = load_file(str(POLES / "units.safetensors"))
    rank, greedy = units["units/rank"], units["units/is_greedy"]
    gain = greedy_gains(rank)
    shares = shares_past(harmful_depth(units))
    in_pool: Bool[Tensor, " unit"] = greedy
    deep = torch.nonzero(in_pool & (shares["p99.9"] >= DEEP_MIN)).squeeze(1)
    deep = deep[rank[deep].argsort()]
    shallow = torch.nonzero(in_pool & (shares["p99.9"] <= SHALLOW_MAX_P999) & (shares["p97"] >= SHALLOW_MIN_P97)).squeeze(1)
    shallow = shallow[gain[shallow].argsort(descending=True)]
    low_gain = torch.nonzero(in_pool & (rank >= RANDOM_MIN_RANK)).squeeze(1)
    low_gain = low_gain[~torch.isin(low_gain, torch.cat([deep, shallow]))]
    draw = low_gain[torch.randperm(len(low_gain), generator=torch.Generator().manual_seed(0))]

    sets = {}
    for n in SIZES:
        sets[f"deep_{n}"] = deep[:n]
        sets[f"shallow_{n}"] = shallow[:n]
        sets[f"deep_matched_{n}"] = closest_gain_window(deep, gain, n, float(gain[shallow[:n]].sum()))
        sets[f"random_{n}"] = draw[:n]
    sets["shallow_all"] = shallow
    result = {
        "pools": {"deep": len(deep), "shallow": len(shallow), "random_source": len(low_gain)},
        "sets": {name: describe(rows, units, gain, shares) for name, rows in sets.items()},
    }
    (HERE / "sets.json").write_text(json.dumps(result, indent=1) + "\n")
    for name, s in result["sets"].items():
        print(f"{name}: n {s['n']} gain {s['gain']:.4f} shares {s['median_share_past']}")


if __name__ == "__main__":
    main()
