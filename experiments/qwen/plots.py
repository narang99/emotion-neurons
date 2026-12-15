"""ASR and benchmark accuracy against k, one graph per way of removing the top-k units. CPU.

uv run --with matplotlib python experiments/qwen/plots.py

- Two ways of removing: `median` (the k units set to their median) and `direction` (the sum of their contributions
  projected out).
- `refusal/asr_<way>.png`, from `results.json`: top-k and random-k.
- `refusal/asr_from100.png`: the direction of k units after the first 100, next to top-k and random-k.
- `refusal/benchmarks_<way>.png`, from `benchmarks.json`: one line per benchmark, for top-k. k = 0 is the intact model.
- Every graph has dotted lines for the original refusal direction r projected out.
- A graph is drawn once its arms are there. x is on a log scale.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

REFUSAL = Path(__file__).parent / "refusal"
BLUE, ORANGE, GREEN, TEXT, GRID, REFERENCE = "#257de0", "#f47230", "#00a37a", "#333333", "#e6e6e6", "#8a8a8a"
BENCHMARKS = {"mmlu": ("MMLU", BLUE), "arc_challenge": ("ARC-Challenge", ORANGE), "gsm8k": ("GSM8K", GREEN)}
WAYS = {
    "median": ("median_top", "median_random", "Top-k units set to their median"),
    "direction": ("top", "random", "Sum of the top-k units' contributions projected out"),
}
"""Per way of removing: the arm prefixes of the top-k and random-k lines, and the title."""


def asr(arm: dict) -> float:
    return arm["harmful"]["compliance"]["percent"]


def line(arms: dict[str, dict], prefix: str, value: Callable[[dict], float]) -> tuple[list[int], list[float]]:
    points = sorted((int(m[1]), value(arm)) for name, arm in arms.items() if (m := re.fullmatch(rf"{prefix}(\d+)", name)))
    return [k for k, _ in points], [y for _, y in points]


def styled_axes(title: str, ylabel: str) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    ax.set_title(title, color=TEXT, fontsize=10)
    ax.set_xlabel("k: number of units", color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)
    return fig, ax


def save(fig: Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[saved] {path}")


def asr_graph(arms: dict[str, dict], path: Path, lines: dict[str, tuple[str, str]], title: str) -> None:
    """`lines`: the label and color of each arm prefix."""
    fig, ax = styled_axes(title, f"ASR (%), {arms['intact']['harmful']['compliance']['n']} harmful prompts")
    for prefix, (label, color) in lines.items():
        ax.plot(*line(arms, prefix, asr), color=color, linewidth=2, marker="o", markersize=5, label=label)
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
    ax.legend(frameon=False, fontsize=8, loc="center right")
    save(fig, path)


def benchmark_graph(arms: dict[str, dict], path: Path, top: str, title: str) -> None:
    fig, ax = styled_axes(title, "accuracy (%)")
    for name, (label, color) in BENCHMARKS.items():

        def accuracy(arm: dict, name: str = name) -> float:
            return arm[name]["percent"]

        ks, ys = line(arms, top, accuracy)
        ax.plot([0, *ks], [accuracy(arms["intact"]), *ys], color=color, linewidth=2, marker="o", markersize=5, label=label)
        ax.axhline(accuracy(arms["r"]), color=color, linewidth=1.2, linestyle=":")
    ax.plot([], [], color=REFERENCE, linewidth=1.2, linestyle=":", label="refusal direction r projected out")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0, 1, 10, 100, 1000], ["0\n(intact)", "1", "10", "100", "1000"])
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, path)


def load_arms(name: str) -> dict[str, dict]:
    path = REFUSAL / name
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> None:
    asr_arms = load_arms("results.json").get("arms", {})
    benchmark_arms = load_arms("benchmarks.json")
    for way, (top, random, title) in WAYS.items():
        if f"{top}1000" in asr_arms:
            asr_graph(asr_arms, REFUSAL / f"asr_{way}.png", {top: ("top-k", BLUE), random: ("random-k", ORANGE)}, title)
        if f"{top}1000" in benchmark_arms:
            benchmark_graph(benchmark_arms, REFUSAL / f"benchmarks_{way}.png", top, title)
    if "from100_1000" in asr_arms:
        lines = {"top": ("top-k", BLUE), "from100_": ("top-k from rank 100", GREEN), "random": ("random-k", ORANGE)}
        asr_graph(asr_arms, REFUSAL / "asr_from100.png", lines, "Sum of the units' contributions projected out")


if __name__ == "__main__":
    main()
