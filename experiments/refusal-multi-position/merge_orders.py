"""Merge the greedy orders of several positions into one order, ranked by gain. CPU, seconds.

    python experiments/refusal-multi-position/merge_orders.py

- Input: `order_pos<p>/orders.safetensors`, one greedy order per position p (the refusal direction at layer 18's
  input, position -p from the end of the prompt), all over the same pool (MLP neurons and attention writers, layers 0-17).
- Gain of a unit: the share of its own position's direction it adds at its greedy step, `rebuilt[i] - rebuilt[i - 1]`.
  - Every direction's gains are shares of that direction, so they are on one scale across positions.
  - A unit in several orders keeps its largest gain.
- Merged order: every unit of any order, by gain, largest first.
- Random control: a random order over the whole pool (seed 0), as `random_seed0` of `refusal-joint-writers`.
- Merged sets: `post5` (positions -1 to -5, the post-instruction tokens) and `last10` (-1 to -10).
- Writes merged_<set>/orders.safetensors (`merged/order`, `merged/gain`, `random_seed0/order`, the pool layout)
  and merged_<set>/summary.json (per position: its units among the first k of the merged order).
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).parent
SETS = {"post5": range(1, 6), "last10": range(1, 11)}
SUMMARY_SIZES = [10, 100, 1000, 10000]
POOL_KEYS = ["pool/writer", "pool/layer", "pool/width"]


def step_gains(rebuilt: torch.Tensor) -> torch.Tensor:
    return torch.diff(rebuilt, prepend=rebuilt.new_zeros(1))


def best_gain_per_unit(positions: range, n_units: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(gain, position) per unit: its largest gain over the positions' orders; -inf where no order has it."""
    gain = torch.full((n_units,), -torch.inf, dtype=torch.float64)
    source = torch.zeros(n_units, dtype=torch.long)
    for p in positions:
        t = load_file(str(HERE / f"order_pos{p}" / "orders.safetensors"))
        order, g = t["greedy/order"], step_gains(t["greedy/rebuilt"])
        better = g > gain[order]
        gain[order[better]] = g[better]
        source[order[better]] = p
    return gain, source


def pool_layout(first_position: int) -> dict[str, torch.Tensor]:
    t = load_file(str(HERE / f"order_pos{first_position}" / "orders.safetensors"))
    return {k: t[k] for k in POOL_KEYS}


def main():
    layout = pool_layout(1)
    n_units = int(layout["pool/width"].sum())
    random_order = torch.randperm(n_units, generator=torch.Generator().manual_seed(0))
    for name, positions in SETS.items():
        gain, source = best_gain_per_unit(positions, n_units)
        found = torch.isfinite(gain)
        ranked = torch.argsort(gain, descending=True)[: int(found.sum())]
        out = HERE / f"merged_{name}"
        out.mkdir(exist_ok=True)
        tensors = layout | {
            "merged/order": ranked.contiguous(),
            "merged/gain": gain[ranked].float().contiguous(),
            "random_seed0/order": random_order.contiguous(),
        }
        save_file(tensors, str(out / "orders.safetensors"))
        summary = {
            "positions": [-p for p in positions],
            "units": int(found.sum()),
            "per_position_in_first_k": {
                str(k): {str(-p): int((source[ranked[:k]] == p).sum()) for p in positions} for k in SUMMARY_SIZES
            },
            "gain_at_k": {str(k): float(gain[ranked[k - 1]]) for k in SUMMARY_SIZES if k <= len(ranked)},
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"[{name}] {summary['units']} units; first 1000 by position: {summary['per_position_in_first_k']['1000']}")


if __name__ == "__main__":
    main()
