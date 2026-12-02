"""One sideways histogram of harmful-mean depth per 50 greedy ranks, all in one row: depth_row.jpg. CPU.

    uv run --with matplotlib python experiments/refusal-qwen3-sparse-poles/plot_row.py

- Depth: the percentile of the unit's harmful mean in its own general-text distribution, on the side Δā points to
  (`analyze.py`). 50 is the median, 100 is past every text token.
- Rank bins of RANK_BIN ranks (1-50, 51-100, ...). Each bin gets one slot on x.
- In its slot, a bin's histogram is drawn sideways: one row per depth bin (DEPTH_EDGES), bar length is the share
  of the bin's units in that depth bin. A full slot is 100% of the bin's units, the same scale in every slot.
- The depth bins are uneven (0-50 ... 99-100) and each is drawn as a row of equal height.
  - On a linear 0-100 axis the pole (95-100) is 5% of the height and cannot be read.
  - So y is a list of bins, not a continuous scale.
- The last slot is the 1,000 random units, the reference.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RANK_BIN = 50
DEPTH_EDGES = np.array([0, 50, 75, 90, 95, 99, 100])
SLOT_WIDTH = 0.9
ROW_HEIGHT = 0.9
GREEDY_COLOR, RANDOM_COLOR = "#257de0", "#8a8a8a"
TEXT, GRID = "#333333", "#e6e6e6"


def depth_shares(depths: np.ndarray) -> np.ndarray:
    # Depth 100 sits on the last edge; np.histogram puts it in the last bin (99-100).
    counts, _ = np.histogram(depths, bins=DEPTH_EDGES)
    return counts / len(depths)


def sideways_histogram(ax, slot: int, depths: np.ndarray, color: str) -> None:
    rows = np.arange(len(DEPTH_EDGES) - 1)
    ax.barh(
        rows,
        SLOT_WIDTH * depth_shares(depths),
        height=ROW_HEIGHT,
        left=slot - SLOT_WIDTH / 2,
        align="center",
        color=color,
        lw=0,
        zorder=2,
    )


def style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=8, left=False)


def main():
    rows = json.loads((HERE / "units.json").read_text())
    greedy = sorted([r for r in rows if r["is_greedy"]], key=lambda r: r["rank"])
    depth = np.array([r["harmful_depth"] for r in greedy])
    random = np.array([r["harmful_depth"] for r in rows if not r["is_greedy"]])
    n_bins = len(depth) // RANK_BIN

    fig, ax = plt.subplots(figsize=(16, 4.5))
    for b in range(n_bins):
        sideways_histogram(ax, b, depth[b * RANK_BIN : (b + 1) * RANK_BIN], GREEDY_COLOR)
    random_slot = n_bins + 1
    sideways_histogram(ax, random_slot, random, RANDOM_COLOR)

    n_rows = len(DEPTH_EDGES) - 1
    for boundary in np.arange(n_rows + 1) - 0.5:
        ax.axhline(boundary, color=GRID, lw=0.8, zorder=0)
    labels = ["0-50", "50-75", "75-90", "90-p95", "p95-p99", "p99-100"]
    ax.set_yticks(np.arange(n_rows), labels)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ticks = [b for b in range(n_bins) if b % 10 == 0] + [random_slot]
    tick_labels = [f"{b * RANK_BIN + 1}-{(b + 1) * RANK_BIN}" for b in ticks[:-1]] + ["random"]
    ax.set_xticks(ticks, tick_labels)
    ax.set_xlim(-0.6, random_slot + 0.6)
    ax.set_xlabel(
        f"greedy rank, bins of {RANK_BIN}  (each slot is a sideways histogram; a full slot = 100% of the bin's units)", color=TEXT
    )
    ax.set_ylabel("depth of the harmful mean\n(percentile bins)", color=TEXT)
    ax.set_title(
        "Qwen3-8B refusal direction: depth of the harmful mean, per 50 greedy ranks", color=TEXT, fontsize=11, loc="left"
    )
    style(ax)
    fig.savefig(HERE / "depth_row.jpg", dpi=150, bbox_inches="tight", pil_kwargs={"quality": 92})


if __name__ == "__main__":
    main()
