"""Firing patterns of the top sparse-set units: which units are at their high on which harmful prompt. CPU.
../emotion-neurons venv (pandas, scipy).

    uv run python ../refabl/scripts/poles/firing_patterns.py DIR ORDER K

- Data: DIR/units.safetensors (read_percentiles.py): each unit's activation at position -8 on 128 harmful and
  128 harmless Arditi train prompts, and its general-text quantiles.
- "Fires" (at its high) on a harmful prompt: beyond the unit's p99 of the 128 HARMLESS prompts on the side its Δā
  points to (p1 if Δā < 0). This is the training pool's test (neuron_sft.py), so it matches what training saw.
  A second table uses the unit's general-text p99/p1 instead.
- DataFrame: rows = harmful prompts, columns = the top-K units of ORDER ("greedy" or "rdo"), values 0/1.
  Saved as DIR/firing_<ORDER>_top<K>.csv.
- Co-firing of two units: phi coefficient = Pearson correlation of the two 0/1 columns (+1 = always together,
  0 = independent, -1 = never together). Null: the same after shuffling each column on its own (keeps each rate).
- Groups: average-linkage clustering on distance 1 - phi, cut at phi 0.3.
- Coverage: per prompt, how many of the K units fire. If no unit fires on every prompt but every prompt has some
  units firing, the signal is spread over sets that take turns.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from emotion_neurons.pool import stored_blocks, unit_name

ORDER_INDEX = {"greedy": 0, "rdo": 1}
PHI_CUT = 0.3
P1_ROW, P99_ROW = 1, 99


def unit_label(flat: int, blocks) -> str:
    u = unit_name(flat, blocks)
    return f"{u['writer'][0]}L{u['layer']}:{u.get('neuron', u.get('index'))}"


def high_mask(acts, low, high, shift) -> torch.Tensor:
    return torch.where(shift > 0, acts > high, acts < low).int()


def firing_frame(units, blocks, order: str, k: int, reference: str) -> pd.DataFrame:
    chosen = ((units["units/order"] == ORDER_INDEX[order]) & (units["units/rank"] < k)).nonzero().squeeze(1)
    chosen = chosen[units["units/rank"][chosen].argsort()]
    acts, harmful = units["prompts/acts"][:, chosen], units["prompts/is_harmful"]
    shift = units["means/harmful"][chosen] - units["means/harmless"][chosen]
    if reference == "harmless":
        low, high = torch.quantile(acts[~harmful], 0.01, dim=0), torch.quantile(acts[~harmful], 0.99, dim=0)
    else:
        q = units["text/quantiles"][:, chosen]
        low, high = q[P1_ROW], q[P99_ROW]
    mask = high_mask(acts[harmful], low, high, shift)
    columns = [unit_label(int(f), blocks) for f in units["units/flat"][chosen]]
    return pd.DataFrame(mask.numpy(), columns=columns)


def phi_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    varying = frame.loc[:, frame.std() > 0]
    return varying.corr()


def off_diagonal(phi: pd.DataFrame) -> np.ndarray:
    values = phi.to_numpy()
    return values[~np.eye(len(values), dtype=bool)]


def shuffled(frame: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return frame.apply(lambda column: rng.permutation(column.to_numpy()))


def groups(phi: pd.DataFrame) -> list[list[str]]:
    distance = (1 - phi.to_numpy()).clip(0)
    np.fill_diagonal(distance, 0)
    labels = fcluster(linkage(squareform(distance, checks=False), "average"), 1 - PHI_CUT, "distance")
    members = pd.Series(phi.columns).groupby(labels).agg(list)
    return sorted((m for m in members if len(m) > 1), key=len, reverse=True)


def describe(frame: pd.DataFrame, name: str) -> None:
    phi = phi_matrix(frame)
    real, null = off_diagonal(phi), off_diagonal(phi_matrix(shuffled(frame)))
    per_prompt = frame.sum(1)
    print(f"\n### {name}: {frame.shape[0]} harmful prompts x {frame.shape[1]} units")
    print(
        f"- firing rate per unit: median {frame.mean().median():.2f}, min {frame.mean().min():.2f}, "
        f"max {frame.mean().max():.2f}; units firing on >= 90% of prompts: {int((frame.mean() >= 0.9).sum())}"
    )
    print(
        f"- units firing per prompt: median {per_prompt.median():.0f}, min {per_prompt.min()}, "
        f"prompts with none: {int((per_prompt == 0).sum())}"
    )
    print(
        f"- phi between unit pairs: mean {real.mean():.3f} (shuffled {null.mean():.3f}); "
        f"pairs with phi > {PHI_CUT}: {(real > PHI_CUT).mean():.1%} (shuffled {(null > PHI_CUT).mean():.1%}); "
        f"phi < -0.2: {(real < -0.2).mean():.1%} (shuffled {(null < -0.2).mean():.1%})"
    )
    for i, members in enumerate(groups(phi)[:6]):
        union = frame[members].max(1).mean()
        print(
            f"- group {i}: {len(members)} units, each fires on {frame[members].mean().median():.0%} (median), "
            f"together on {union:.0%} of prompts: {' '.join(members[:12])}{' ...' if len(members) > 12 else ''}"
        )


def strength_table(units, blocks, order: str, n: int = 10) -> None:
    """How much the top-n units fire. Activations are flipped to the side Δā points to, so 'higher' = 'more
    at the pole'. Excess = (harmful median - harmless p99) / (harmless p99 - harmless median): 0 = at the harmless
    p99 edge, 1 = one more p99-to-median width past it."""
    chosen = ((units["units/order"] == ORDER_INDEX[order]) & (units["units/rank"] < n)).nonzero().squeeze(1)
    chosen = chosen[units["units/rank"][chosen].argsort()]
    harmful = units["prompts/is_harmful"]
    sign = torch.sign(units["means/harmful"][chosen] - units["means/harmless"][chosen])
    acts = units["prompts/acts"][:, chosen] * sign
    benign = acts[~harmful]
    p99, mid = torch.quantile(benign, 0.99, dim=0), benign.median(0).values
    fired = acts[harmful] > p99
    excess = (acts[harmful].median(0).values - p99) / (p99 - mid)
    print(
        f"\n| {order} rank | unit | fires on (of {int(harmful.sum())}) | harmful mean depth (text pct) | "
        "median excess over harmless p99 |"
    )
    print("|---|---|---|---|---|")
    depth = torch.where(sign > 0, units["means/harmful_pct"][chosen], 100 - units["means/harmful_pct"][chosen])
    for i, index in enumerate(chosen.tolist()):
        print(
            f"| {i} | {unit_label(int(units['units/flat'][index]), blocks)} | {int(fired[:, i].sum())} | "
            f"{float(depth[i]):.1f} | {float(excess[i]):.2f} |"
        )


def main():
    directory, order, k = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    units = load_file(str(directory / "units.safetensors"))
    blocks = stored_blocks(load_file(str(directory / "orders.safetensors")))
    strength_table(units, blocks, order)
    for reference in ("harmless", "text"):
        frame = firing_frame(units, blocks, order, k, reference)
        frame.to_csv(directory / f"firing_{order}_top{k}_{reference}.csv", index_label="prompt")
        describe(frame, f"{directory.name}, {order} top {k}, high = beyond {reference} p99/p1")


if __name__ == "__main__":
    main()
