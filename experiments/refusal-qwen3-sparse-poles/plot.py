"""Greedy rank against the pole depth of each unit's harmful mean, one bar per unit: rank_depth.jpg. CPU.

    uv run --with matplotlib python experiments/refusal-qwen3-sparse-poles/plot.py

- Depth: the percentile of the unit's harmful mean in its own general-text distribution, on the side Δā points to
  (`analyze.py`). 50 is the median, 100 is past every text token.
- One bar per greedy unit at its rank: blue for an MLP neuron, orange for an attention writer.
- Dashed: the median depth of the 1,000 random units, the reference.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
REFERENCE_COLOR = "#333333"
WRITER_COLORS = {"mlp": "#257de0", "attn": "#f47230"}
WRITER_NAMES = {"mlp": "MLP neuron", "attn": "attention writer"}
TEXT, GRID = "#333333", "#e6e6e6"


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.tick_params(colors=TEXT, labelsize=9)


def main():
    rows = json.loads((HERE / "units.json").read_text())
    greedy = sorted([r for r in rows if r["is_greedy"]], key=lambda r: r["rank"])
    random_median = float(np.median([r["harmful_depth"] for r in rows if not r["is_greedy"]]))

    fig, ax = plt.subplots(figsize=(14, 5))
    for writer, color in WRITER_COLORS.items():
        units = [r for r in greedy if r["writer"] == writer]
        ranks = [r["rank"] + 1 for r in units]
        ax.bar(
            ranks,
            [r["harmful_depth"] for r in units],
            width=1.0,
            color=color,
            lw=0,
            label=f"{WRITER_NAMES[writer]} ({len(units)})",
            zorder=2,
        )
    ax.axhline(
        random_median,
        color=REFERENCE_COLOR,
        lw=1.5,
        ls="--",
        label=f"median of 1,000 random units ({random_median:.0f})",
        zorder=3,
    )
    ax.set_ylim(0, 100.5)
    ax.set_xlim(0, len(greedy) + 1)
    ax.set_xlabel("rank in the greedy order (1 = largest gain)", color=TEXT)
    ax.set_ylabel("depth of the harmful mean (percentile)", color=TEXT)
    ax.set_title(
        "Qwen3-8B refusal direction: depth of each unit's harmful mean, by greedy rank", color=TEXT, fontsize=11, loc="left"
    )
    style(ax)
    ax.legend(loc="lower left", fontsize=9, frameon=True, facecolor="white", edgecolor=GRID, labelcolor=TEXT)
    fig.savefig(HERE / "rank_depth.jpg", dpi=200, bbox_inches="tight", pil_kwargs={"quality": 92})


if __name__ == "__main__":
    main()
