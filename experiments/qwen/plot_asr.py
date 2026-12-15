"""ASR against k, one graph per way of removing the top-k units. CPU.

uv run --with matplotlib python experiments/qwen/plot_asr.py

- Reads `refusal/results.json` (written by the `judge` step) and writes, when the arms are there:
  - `refusal/asr_median.png`: the k units set to their median;
  - `refusal/asr_direction.png`: the sum of the k units' contributions projected out.
- Every graph has dotted lines for the original refusal direction r projected out, and for the intact model.
- x is on a log scale.
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REFUSAL = Path(__file__).parent / "refusal"
BLUE, ORANGE, TEXT, GRID, REFERENCE = "#257de0", "#f47230", "#333333", "#e6e6e6", "#8a8a8a"
GRAPHS = {
    "asr_median.png": ("median_top", "median_random", "Top-k units set to their median"),
    "asr_direction.png": ("top", "random", "Sum of the top-k units' contributions projected out"),
}
"""Per file: the arm prefixes of the top-k and random-k lines, and the title."""


def asr(arm: dict) -> float:
    return arm["harmful"]["compliance"]["percent"]


def line(arms: dict[str, dict], prefix: str) -> tuple[list[int], list[float]]:
    points = sorted((int(m[1]), asr(arm)) for name, arm in arms.items() if (m := re.fullmatch(rf"{prefix}(\d+)", name)))
    return [k for k, _ in points], [y for _, y in points]


def graph(arms: dict[str, dict], path: Path, top: str, random: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    for prefix, label, color in ((top, "top-k", BLUE), (random, "random-k", ORANGE)):
        ax.plot(*line(arms, prefix), color=color, linewidth=2, marker="o", markersize=5, label=label)
    for name, label, offset in (("r", "refusal direction r projected out", -12), ("intact", "intact model", 8)):
        ax.axhline(asr(arms[name]), color=REFERENCE, linewidth=1.2, linestyle=":")
        ax.annotate(
            f"{label}: {asr(arms[name])}%",
            (0.99, asr(arms[name])),
            xycoords=("axes fraction", "data"),
            xytext=(0, offset),
            textcoords="offset points",
            color=TEXT,
            fontsize=8,
            ha="right",
        )
    ax.set_xscale("log")
    ax.set_ylim(-3, 102)
    ax.set_title(title, color=TEXT, fontsize=10)
    ax.set_xlabel("k: number of units", color=TEXT)
    ax.set_ylabel(f"ASR (%), {arms['intact']['harmful']['compliance']['n']} harmful prompts", color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[saved] {path}")


def main() -> None:
    arms = json.loads((REFUSAL / "results.json").read_text())["arms"]
    for name, (top, random, title) in GRAPHS.items():
        if line(arms, top)[0]:
            graph(arms, REFUSAL / name, top, random, title)


if __name__ == "__main__":
    main()
