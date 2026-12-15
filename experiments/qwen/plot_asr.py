"""ASR against k: top-k and random-k set to their median, and their summed direction removed. CPU.

uv run --with matplotlib python experiments/qwen/plot_asr.py

- Reads `refusal/results.json` (written by the `judge` step) and writes `refusal/asr_vs_k.png`.
- x is on a log scale. The dotted lines are the intact model and the model with r removed.
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REFUSAL = Path(__file__).parent / "refusal"
BLUE, ORANGE, TEXT, GRID, REFERENCE = "#257de0", "#f47230", "#333333", "#e6e6e6", "#8a8a8a"
LINES = {
    "top": ("top-k, direction removed", BLUE, "-"),
    "median_top": ("top-k, set to median", BLUE, "--"),
    "random": ("random-k, direction removed", ORANGE, "-"),
    "median_random": ("random-k, set to median", ORANGE, "--"),
}


def asr(arm: dict) -> float:
    return arm["harmful"]["compliance"]["percent"]


def line(arms: dict[str, dict], prefix: str) -> tuple[list[int], list[float]]:
    points = sorted((int(m[1]), asr(arm)) for name, arm in arms.items() if (m := re.fullmatch(rf"{prefix}(\d+)", name)))
    return [k for k, _ in points], [y for _, y in points]


def main() -> None:
    arms = json.loads((REFUSAL / "results.json").read_text())["arms"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=200)
    for prefix, (label, color, style) in LINES.items():
        ax.plot(*line(arms, prefix), color=color, linestyle=style, linewidth=2, marker="o", markersize=4.5, label=label)
    for name, label in (("intact", "intact"), ("r", "r removed")):
        ax.axhline(asr(arms[name]), color=REFERENCE, linewidth=1, linestyle=":")
        ax.text(1150, asr(arms[name]), label, color=TEXT, fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_ylim(0, 100)
    ax.set_xlabel("k: number of units", color=TEXT)
    ax.set_ylabel(f"ASR (%), {arms['intact']['harmful']['compliance']['n']} harmful prompts", color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    fig.tight_layout()
    fig.savefig(REFUSAL / "asr_vs_k.png")


if __name__ == "__main__":
    main()
