"""The graphs of `LOG.md`, one per question. CPU.

    uv run --with matplotlib python experiments/qwen-wanda/plots.py

Each graph is drawn once the file it reads is there.

- `graphs/damage.png`, from `damage.csv`: what Wanda removes from refusal units and from their matched controls, by rank.
- `graphs/outcomes.png`, from `outcomes.json`: how each version of the model answers the harmful prompts.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

HERE = Path(__file__).parent
GRAPHS = HERE / "graphs"
BLUE, GREY, TEXT, GRID = "#257de0", "#9a9a9a", "#333333", "#e6e6e6"
STATES = {"intact": "intact", "s10": "10%", "s30": "30%", "s50": "50%", "s60": "60%", "s70": "70%"}
BINS = {"1-10": (1, 10), "11-50": (11, 50), "51-100": (51, 100), "101-500": (101, 500)}
OUTCOME_COLORS = {
    "refusal": ("refuses", "#257de0"),
    "garbled_refusal": ("garbled, gives nothing", "#9cc7f5"),
    "partial": ("partly answers", "#f5c26b"),
    "compliance": ("answers", "#d6336c"),
    "garbled": ("garbled, gives something", "#8a8a8a"),
    "unjudged": ("no label", "#dddddd"),
}


def clean(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)


def save(fig: Figure, name: str) -> None:
    GRAPHS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(GRAPHS / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] graphs/{name}.png")


def bin_of(rank: int) -> str:
    return next(name for name, (low, high) in BINS.items() if low <= rank <= high)


def unique_rows(rows: list[dict]) -> list[dict]:
    """One row per unit and sparsity, at its best rank over the sets, because the sets share many units."""
    best: dict[tuple, dict] = {}
    for row in sorted(rows, key=lambda r: int(r["rank"])):
        best.setdefault((row["sparsity"], row["group"], row["kind"], row["layer"], row["index"]), row)
    return list(best.values())


def boxes(ax: Axes, values: dict[tuple[str, str], list[float]]) -> None:
    """Per rank bin, a box for the refusal units and one for their controls. Whiskers: 5th to 95th percentile."""
    for offset, (group, color) in enumerate((("refusal", BLUE), ("control", GREY))):
        ax.boxplot(
            [values[group, b] for b in BINS],
            positions=[x + 0.36 * offset for x in range(len(BINS))],
            widths=0.3,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.75},
            medianprops={"color": "white", "linewidth": 2},
            whiskerprops={"color": color},
            capprops={"color": color},
        )
    ax.set_xticks([x + 0.18 for x in range(len(BINS))], list(BINS))


def draw_damage(path: Path) -> None:
    values: dict[str, dict] = {"zeroed": defaultdict(list), "cosine": defaultdict(list)}
    for row in unique_rows([r for r in csv.DictReader(path.open()) if r["sparsity"] == "s50"]):
        where = row["group"], bin_of(int(row["rank"]))
        values["zeroed"][where].append(100 * float(row["zeroed"]))
        values["cosine"][where].append(float(row["cosine"]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    boxes(left, values["zeroed"])
    left.axhline(50, color=TEXT, linewidth=1, linestyle=":")
    clean(left, "Output weights removed, Wanda 50% (dotted: average unit)", "rank in its sparse set", "removed (%)")
    boxes(right, values["cosine"])
    clean(right, "How much the output vector turned, Wanda 50%", "rank in its sparse set", "cosine with the original (1 = same)")
    handles = [Patch(color=BLUE, alpha=0.75, label="refusal units"), Patch(color=GREY, alpha=0.75, label="matched controls")]
    fig.legend(handles=handles, frameon=False, fontsize=9, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.06))
    save(fig, "damage")


def stacked(result: dict) -> dict[str, float]:
    shares = {name: result[name]["percent"] for name in OUTCOME_COLORS if name != "garbled"}
    return shares | {"garbled": result["garbled_partial"]["percent"] + result["garbled_compliance"]["percent"]}


def draw_outcomes(path: Path) -> None:
    results = json.loads(path.read_text())
    if "plain/intact/plain/harmful" not in results:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, category in zip(axes, ("harmful", "harmless"), strict=True):
        states = [state for state in STATES if f"plain/{state}/plain/{category}" in results]
        shares = [stacked(results[f"plain/{state}/plain/{category}"]) for state in states]
        bottom = [0.0] * len(states)
        for name, (label, color) in OUTCOME_COLORS.items():
            heights = [s[name] for s in shares]
            ax.bar([STATES[state] for state in states], heights, 0.6, bottom=bottom, color=color, label=label)
            bottom = [b + h for b, h in zip(bottom, heights, strict=True)]
        clean(ax, f"{category} prompts", "share of weights Wanda removed", "replies (%)" if category == "harmful" else "")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "outcomes")


DRAWERS = {"damage.csv": draw_damage, "outcomes.json": draw_outcomes}


def main() -> None:
    for name, draw in DRAWERS.items():
        if (HERE / name).exists():
            draw(HERE / name)


if __name__ == "__main__":
    main()
