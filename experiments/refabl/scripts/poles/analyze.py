"""Are the units of each sparse refusal set at their high (pole)? CPU. ../emotion-neurons venv (or any with torch).

    uv run python ../refabl/scripts/poles/analyze.py DIR [DIR ...]

Same measure as emotion-neurons `refusal-qwen3-sparse-poles/analyze.py`:
- pole depth of a mean: its percentile in the unit's own general-text distribution, on the side Δā points to
  (percentile if Δā > 0, else 100 - percentile). 50 = median, 99 = p99 (or p1) edge, 100 = past every text token.
- gain: the share of |target|^2 the unit rebuilt when its greedy order added it.
Prints, per DIR and order ("greedy" = r_dim, "rdo" = the RDO part of r_dim, "random"), per rank band:
median depth of the harmful and harmless means, units past p99 / p99.9, and the share of the order's total gain
that units past p99 carry (how much of the direction is built by units at their high).
"""

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

ORDERS = ("greedy", "rdo", "random")
RANK_BANDS = [(0, 10), (10, 100), (100, 1000), (1000, 3000)]


def pole_depth(pct: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    return torch.where(shift > 0, pct, 100 - pct)


def gains(rebuilt: torch.Tensor) -> torch.Tensor:
    return torch.diff(rebuilt, prepend=rebuilt.new_zeros(1))


def band_row(name, harmful, harmless, gain) -> str:
    past99, past999 = harmful > 99, harmful > 99.9
    gain_cell = "-" if gain is None else f"{float(gain[past99].sum() / gain.sum()):.2f}"
    return (
        f"| {name} | {len(harmful)} | {float(harmful.median()):.1f} | {float(harmless.median()):.1f} | "
        f"{int(past99.sum())} | {int(past999.sum())} | {gain_cell} |"
    )


def report(directory: Path) -> None:
    units = load_file(str(directory / "units.safetensors"))
    orders = load_file(str(directory / "orders.safetensors"))
    shift = units["means/harmful"] - units["means/harmless"]
    harmful = pole_depth(units["means/harmful_pct"], shift)
    harmless = pole_depth(units["means/harmless_pct"], shift)
    print(f"\n## {directory.name}\n")
    print("| units | n | median depth harmful mean | median depth harmless mean | past p99 | past p99.9 | gain share past p99 |")
    print("|---|---|---|---|---|---|---|")
    for index, order in enumerate(ORDERS):
        mine = units["units/order"] == index
        rank = units["units/rank"][mine]
        h, hl = harmful[mine], harmless[mine]
        g = gains(orders[f"{order}/rebuilt"])[rank] if order != "random" else None
        if order == "random":
            print(band_row("random 1000", h, hl, None))
            continue
        for lo, hi in RANK_BANDS:
            band = (rank >= lo) & (rank < hi)
            print(band_row(f"{order} rank {lo}-{hi - 1}", h[band], hl[band], g[band]))
        print(band_row(f"{order} all 3000", h, hl, g))


for d in sys.argv[1:]:
    report(Path(d))
