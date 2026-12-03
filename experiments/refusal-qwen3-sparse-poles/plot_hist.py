"""Histograms of the harmful-mean depth of the greedy units, one panel per bucket of ranks: depth_hist.jpg. CPU.

    uv run --with matplotlib python experiments/refusal-qwen3-sparse-poles/plot_hist.py

- Depth: the percentile of the unit's harmful mean in its own general-text distribution, on the side Δā points to
  (`analyze.py`). 50 is the median, 100 is past every text token.
- Buckets of BUCKET ranks (1-100, 101-200, ...), PER_ROW buckets per row: ranks 1-1000 on the first row, 1001-2000 on
  the second, and so on.
- Each panel: x is depth, bins 1 percentile wide; y is the number of units, one scale for every panel.
- Dotted lines at p95 and p99.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
BUCKET, PER_ROW = 100, 10
PANEL_WIDTH, PANEL_HEIGHT = 1.6, 2.4
EDGES = np.arange(0, 101, 1)
BAR_COLOR, TEXT, GRID = "#257de0", "#333333", "#e6e6e6"
LINES = (95, 99)


def depths_in(rows: list[dict], first: int, last: int) -> list[float]:
    return [r["harmful_depth"] for r in rows if r["is_greedy"] and first <= r["rank"] + 1 <= last]


def histogram_panel(ax, depths: list[float], first: int, last: int) -> None:
    ax.hist(depths, bins=EDGES, color=BAR_COLOR, zorder=2)
    for p in LINES:
        ax.axvline(p, color=TEXT, lw=0.8, ls=":", zorder=3)
    ax.set_xticks([0, 50, 100])
    ax.set_xlim(0, 100)
    ax.set_title(f"ranks {first}-{last}", color=TEXT, fontsize=8, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.tick_params(colors=TEXT, labelsize=7)


def main():
    rows = json.loads((HERE / "units.json").read_text())
    n_greedy = sum(r["is_greedy"] for r in rows)
    buckets = [(first, first + BUCKET - 1) for first in range(1, n_greedy + 1, BUCKET)]
    n_rows = len(buckets) // PER_ROW

    fig, axes = plt.subplots(
        n_rows,
        PER_ROW,
        figsize=(PANEL_WIDTH * PER_ROW, PANEL_HEIGHT * n_rows),
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.45, "wspace": 0.3},
    )
    for ax, (first, last) in zip(axes.flat, buckets):
        histogram_panel(ax, depths_in(rows, first, last), first, last)
    for ax in axes[:, 0]:
        ax.set_ylabel("number of units", color=TEXT, fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("depth (percentile)", color=TEXT, fontsize=8)
    fig.suptitle(
        f"Qwen3-8B refusal: depth of the harmful mean, buckets of {BUCKET} greedy ranks. Dotted: p95 and p99.",
        color=TEXT,
        fontsize=10,
        x=0.08,
        ha="left",
    )
    fig.savefig(HERE / "depth_hist.jpg", dpi=150, bbox_inches="tight", pil_kwargs={"quality": 92})


if __name__ == "__main__":
    main()
