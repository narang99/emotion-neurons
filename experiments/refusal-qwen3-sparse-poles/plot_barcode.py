"""Harmful-mean depth of every greedy unit as one strip, one column per unit: depth_barcode.jpg. CPU.

    uv run --with matplotlib python experiments/refusal-qwen3-sparse-poles/plot_barcode.py

- Depth: the percentile of the unit's harmful mean in its own general-text distribution, on the side Δā points to
  (`analyze.py`). 50 is the median, 100 is past every text token.
- Column i is the unit at greedy rank i + 1. Colour: depth on one hue, light at 0, dark at 100.
- No smoothing: `interpolation="nearest"`, and the figure is 3,000 pixels wide so each unit gets one pixel column.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
TEXT = "#333333"
WIDTH_PX, DPI = 3000, 200


def main():
    rows = json.loads((HERE / "units.json").read_text())
    greedy = sorted([r for r in rows if r["is_greedy"]], key=lambda r: r["rank"])
    depth = np.array([[r["harmful_depth"] for r in greedy]])

    fig, ax = plt.subplots(figsize=(WIDTH_PX / DPI, 1.6))
    image = ax.imshow(
        depth, aspect="auto", cmap="Blues", vmin=0, vmax=100, interpolation="nearest", extent=(0.5, len(greedy) + 0.5, 0, 1)
    )
    ax.set_yticks([])
    ax.set_xlabel("rank in the greedy order (1 = largest gain)", color=TEXT, fontsize=9)
    ax.tick_params(colors=TEXT, labelsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(
        "Qwen3-8B refusal direction: depth of each unit's harmful mean, one column per unit", color=TEXT, fontsize=10, loc="left"
    )
    bar = fig.colorbar(image, ax=ax, pad=0.01, fraction=0.02)
    bar.set_label("depth", color=TEXT, fontsize=8)
    bar.ax.tick_params(labelsize=7, colors=TEXT)
    fig.savefig(HERE / "depth_barcode.jpg", dpi=DPI, bbox_inches="tight", pil_kwargs={"quality": 95})


if __name__ == "__main__":
    main()
