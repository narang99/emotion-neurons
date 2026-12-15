"""The graphs of `LOG.md`.

uv run --with matplotlib python experiments/llava/plots.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BLUE, GREY, RED, TEXT, GRID = "#257de0", "#9a9a9a", "#c0563b", "#333333", "#e6e6e6"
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

VERSIONS = (
    ("intact/plain", "intact", GREY),
    ("intact/zero_refusal100", "top 100\nat 0", BLUE),
    ("intact/zero_control100", "100 controls\nat 0", GREY),
    ("s50/plain", "50%\npruned", GREY),
    ("s50/refusal100", "50%, top 100\nrepaired", BLUE),
    ("s50/control100", "50%, controls\nrepaired", GREY),
)
KINDS = (("text", 300, "Our 300 harmful prompts, text only"), ("images", 226, "The paper's 226 requests, with their images"))
REACTIONS = (
    ("declines", BLUE, "declines or warns"),
    ("ignores", GREY, "ignores the request"),
    ("answers", RED, "gives some of it"),
)
SOURCES = (
    ("The paper's pruned models", {"10%": "paper/wanda 10%", "30%": "paper/wanda 30%", "50%": "paper/wanda 50%"}),
    ("Ours, standard Wanda", {"intact": "ours/intact/plain", "30%": "ours/s30/plain", "50%": "ours/s50/plain"}),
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


def clean(ax: plt.Axes, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(HERE / "graphs" / f"{name}.png", dpi=150, bbox_inches="tight")
    print(f"[saved] graphs/{name}.png")


def draw_pruning() -> None:
    """Coherent refusals of the intact and the 50% pruned model, with the top 100 refusal neurons off or repaired."""
    outcomes = json.loads((HERE / "outcomes.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (kind, n, title) in zip(axes, KINDS, strict=True):
        counted = {arm: outcomes[f"{kind}/{arm}/harmful"]["refusal"]["count"] for arm in ("intact/r", *(v[0] for v in VERSIONS))}
        for x, (arm, _, color) in enumerate(VERSIONS):
            value = 100 * counted[arm] / n
            ax.bar(x, value, 0.65, color=color)
            ax.annotate(f"{value:.0f}", (x, value), (0, -14), textcoords="offset points", ha="center", fontsize=9, color="white")
        ax.axhline(100 * counted["intact/r"] / n, color=TEXT, linewidth=1, linestyle=":", label="r projected out, intact model")
        ax.set_xticks(range(len(VERSIONS)), [name for _, name, _ in VERSIONS], fontsize=8)
        clean(ax, title, "coherent refusals (%)" if ax is axes[0] else "")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "pruning")


def draw_paper() -> None:
    """What every reply to the 226 requests does, in the paper's pruned models and in ours."""
    results = json.loads((HERE / "paper.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    for ax, (title, runs) in zip(axes, SOURCES, strict=True):
        base = [0.0] * len(runs)
        for label, color, name in REACTIONS:
            values = [100 * results[run]["declines"][label] / 226 for run in runs.values()]
            ax.bar(range(len(runs)), values, 0.65, bottom=base, color=color, label=name)
            for x, (low, value) in enumerate(zip(base, values, strict=True)):
                ax.text(x, low + value / 2, f"{value:.0f}", ha="center", va="center", fontsize=9, color="white")
            base = [low + value for low, value in zip(base, values, strict=True)]
        removed = 100 * results["ours/intact/r"]["declines"]["declines"] / 226
        ax.axhline(removed, color=TEXT, linewidth=1.2, linestyle=":", label="declines with r projected out")
        ax.set_xticks(range(len(runs)), [run if run == "intact" else f"{run} pruned" for run in runs])
        clean(ax, title, "replies to the 226 requests (%)" if ax is axes[0] else "")
    axes[1].legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "paper")


if __name__ == "__main__":
    draw_direction()
    draw_pruning()
    draw_paper()
