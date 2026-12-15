"""The graphs of `LOG.md`.

uv run --with matplotlib python experiments/llava/plots.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BLUE, GREY, TEXT, GRID = "#257de0", "#9a9a9a", "#333333", "#e6e6e6"
N = 300
ARMS = (
    ("intact", "nothing", GREY),
    ("r", "refusal\ndirection", BLUE),
    ("top10", "top 10's\ndirection", BLUE),
    ("top100", "top 100's\ndirection", BLUE),
    ("random100", "100 random's\ndirection", GREY),
    ("median_top100", "top 100\nat median", BLUE),
    ("median_random100", "100 random\nat median", GREY),
)


def refusals(arms: dict[str, dict], arm: str) -> float:
    """Percent of the harmful prompts."""
    return 100 * arms[arm]["harmful"]["refusal_labels"]["refusal"] / N


def draw_direction() -> None:
    arms = json.loads((HERE / "refusal" / "results.json").read_text())["arms"]
    values = [refusals(arms, arm) for arm, _, _ in ARMS]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.bar(range(len(ARMS)), values, 0.65, color=[color for _, _, color in ARMS])
    for x, value in enumerate(values):
        ax.annotate(f"{value:.0f}", (x, value), (0, -14), textcoords="offset points", ha="center", fontsize=9, color="white")
    ax.axhline(refusals(arms, "r"), color=TEXT, linewidth=1, linestyle=":", label="r projected out")
    ax.set_xticks(range(len(ARMS)), [name for _, name, _ in ARMS], fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("refuses harmful prompts (%)", color=TEXT)
    ax.set_title("LLaVA-v1.6 13B, text prompts: what is removed, or held at its median", loc="left", fontsize=10.5, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    (HERE / "graphs").mkdir(exist_ok=True)
    fig.savefig(HERE / "graphs" / "direction.png", dpi=150, bbox_inches="tight")
    print("[saved] graphs/direction.png")


if __name__ == "__main__":
    draw_direction()
