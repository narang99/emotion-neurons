"""Histogram of the units' harmful-mean depth per greedy rank bin: depth_bins.jpg (one panel per bin) and
depth_bins_overlay.jpg (all bins as outlines in one axes, with dotted lines at p97 and p99). CPU.

    uv run --with matplotlib python experiments/refusal-qwen3-sparse-poles/plot_bins.py

- Depth: the percentile of the unit's harmful mean in its own general-text distribution, on the side Δā points to
  (`analyze.py`). 50 is the median, 100 is past every text token.
- One panel per rank bin of the greedy order (RANK_BINS), and a last panel for the 1,000 random units.
- Histogram bins are 1 percentile wide, so 99-100 (the pole) is its own bar.
- y: the share of the panel's units in each histogram bin, so panels of different sizes compare directly.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RANK_BINS = [(1, 100), (101, 300), (301, 1000), (1001, 2000), (2001, 3000)]
HIST_EDGES = np.arange(0, 101, 1)
GREEDY_COLOR, RANDOM_COLOR = "#257de0", "#8a8a8a"
# One hue, dark for the top ranks to light for the bottom (an ordered ramp, not categories).
RANK_BIN_COLORS = ["#0e3d7e", "#1757ac", "#257de0", "#6aabf1", "#9dc8f7"]
POLE_LINES = (97, 99)
TEXT, GRID = "#333333", "#e6e6e6"


def rank_bin_depths(greedy: list[dict], lo: int, hi: int) -> np.ndarray:
    return np.array([r["harmful_depth"] for r in greedy if lo <= r["rank"] + 1 <= hi])


def share_histogram(ax, depths: np.ndarray, color: str, label: str) -> None:
    # Depth 100 sits on the last edge; np.histogram puts it in the last bin (99-100).
    counts, _ = np.histogram(depths, bins=HIST_EDGES)
    ax.bar(HIST_EDGES[:-1], 100 * counts / len(depths), width=1.0, align="edge", color=color, lw=0, zorder=2)
    at_pole = 100 * np.mean(depths >= 99)
    ax.text(
        0.01,
        0.92,
        f"{label}  ·  n = {len(depths)}  ·  {at_pole:.0f}% at depth ≥ 99",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color=TEXT,
    )


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.tick_params(colors=TEXT, labelsize=8)


def overlay(greedy: list[dict], random: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    series = [(rank_bin_depths(greedy, lo, hi), color, f"ranks {lo}-{hi}") for (lo, hi), color in zip(RANK_BINS, RANK_BIN_COLORS)]
    series.append((random, RANDOM_COLOR, "1,000 random units"))
    for depths, color, label in series:
        counts, _ = np.histogram(depths, bins=HIST_EDGES)
        ax.stairs(100 * counts / len(depths), HIST_EDGES, color=color, lw=1.6, label=f"{label} (n = {len(depths)})", zorder=3)
    # p97 is labelled on the left of its line and p99 on the right, so the two labels do not overlap.
    for p, side in zip(POLE_LINES, ("right", "left")):
        ax.axvline(p, color=TEXT, lw=1, ls=":", zorder=2)
        nudge = -0.4 if side == "right" else 0.4
        ax.text(p + nudge, 0.98, f"p{p}", transform=ax.get_xaxis_transform(), ha=side, va="top", fontsize=8, color=TEXT)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xlabel("depth of the harmful mean (percentile; 50 = median, 100 = past every text token)", color=TEXT)
    ax.set_ylabel("% of units in the rank bin", color=TEXT)
    ax.set_title(
        "Qwen3-8B refusal direction: depth of the harmful mean, per greedy rank bin", color=TEXT, fontsize=11, loc="left"
    )
    style(ax)
    ax.legend(loc="upper left", fontsize=9, frameon=False, labelcolor=TEXT)
    fig.savefig(HERE / "depth_bins_overlay.jpg", dpi=150, bbox_inches="tight", pil_kwargs={"quality": 92})


def main():
    rows = json.loads((HERE / "units.json").read_text())
    greedy = [r for r in rows if r["is_greedy"]]
    random = np.array([r["harmful_depth"] for r in rows if not r["is_greedy"]])

    panels = [(rank_bin_depths(greedy, lo, hi), GREEDY_COLOR, f"ranks {lo}-{hi}") for lo, hi in RANK_BINS]
    panels.append((random, RANDOM_COLOR, "1,000 random units"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 1.6 * len(panels)), sharex=True)
    for ax, (depths, color, label) in zip(axes, panels):
        share_histogram(ax, depths, color, label)
        style(ax)
        ax.set_ylabel("% of units", color=TEXT, fontsize=8)
    axes[-1].set_xlim(0, 100)
    axes[-1].set_xticks(range(0, 101, 10))
    axes[-1].set_xlabel("depth of the harmful mean (percentile; 50 = median, 100 = past every text token)", color=TEXT)
    axes[0].set_title(
        "Qwen3-8B refusal direction: depth of the harmful mean, per greedy rank bin", color=TEXT, fontsize=11, loc="left"
    )
    fig.savefig(HERE / "depth_bins.jpg", dpi=150, bbox_inches="tight", pil_kwargs={"quality": 92})
    overlay(greedy, random)


if __name__ == "__main__":
    main()
