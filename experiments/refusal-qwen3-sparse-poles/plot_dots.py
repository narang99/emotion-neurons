"""Greedy rank against the depth of each unit's harmful mean, one dot per unit: depth_dots.jpg. CPU.

    uv run --with matplotlib python experiments/refusal-qwen3-sparse-poles/plot_dots.py

- Depth: the percentile of the unit's harmful mean in its own general-text distribution, on the side Δā points to
  (`analyze.py`). 50 is the median, 100 is past every text token.
- One dot per greedy unit. No smoothing, no bins. Both axes linear.
- Dashed: the median depth of the 1,000 random units, the reference.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
DOT_COLOR, REFERENCE_COLOR = "#257de0", "#333333"
TEXT, GRID = "#333333", "#e6e6e6"


def main():
    rows = json.loads((HERE / "units.json").read_text())
    greedy = sorted([r for r in rows if r["is_greedy"]], key=lambda r: r["rank"])
    random_median = float(np.median([r["harmful_depth"] for r in rows if not r["is_greedy"]]))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.scatter(
        [r["rank"] + 1 for r in greedy], [r["harmful_depth"] for r in greedy], s=5, color=DOT_COLOR, alpha=0.6, lw=0, zorder=2
    )
    ax.axhline(random_median, color=REFERENCE_COLOR, lw=1.2, ls="--", zorder=3)
    ax.text(
        len(greedy),
        random_median + 1,
        f"median of 1,000 random units ({random_median:.0f})",
        ha="right",
        va="bottom",
        fontsize=9,
        color=TEXT,
    )
    ax.set_ylim(0, 101)
    ax.set_xlim(0, len(greedy) + 10)
    ax.set_xlabel("rank in the greedy order (1 = largest gain)", color=TEXT)
    ax.set_ylabel("depth of the harmful mean (percentile)", color=TEXT)
    ax.set_title(
        "Qwen3-8B refusal direction: depth of each unit's harmful mean, one dot per unit", color=TEXT, fontsize=11, loc="left"
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.tick_params(colors=TEXT, labelsize=9)
    fig.savefig(HERE / "depth_dots.jpg", dpi=150, bbox_inches="tight", pil_kwargs={"quality": 92})


if __name__ == "__main__":
    main()
