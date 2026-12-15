"""ASR and benchmark cost against k. CPU.

uv run --with matplotlib python experiments/qwen/plots.py

- Two ways of removing the top-k units: `median` (set to their median) and `direction` (the sum of their contributions
  projected out).
- `refusal/asr_<way>.png`, from `results.json`: ASR of top-k and random-k.
- `refusal/asr_from100.png`: the direction of k units after the first 100, next to top-k and random-k.
- `refusal/asr_and_benchmarks_<way>.png`: the ASR panel, and next to it the benchmark cost of top-k (`benchmarks.json`).
  - Cost: the change in accuracy as a percentage of the intact model's. Example: 76.0% to 74.1% is -2.5%.
- Dotted lines: the original refusal direction r projected out, and the intact model.
  - In the benchmark panel r has one dotted line per benchmark, in that benchmark's color, and the intact
    model is the solid grey line at 0.
- A figure is drawn once its arms are there. x is on a log scale.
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
BLUE, ORANGE, GREEN, PURPLE, PINK, TEXT, GRID, REFERENCE = (
    "#257de0",
    "#f47230",
    "#00a37a",
    "#8e5bd0",
    "#d6336c",
    "#333333",
    "#e6e6e6",
    "#8a8a8a",
)
BENCHMARKS = {"mmlu": ("MMLU", PURPLE), "arc_challenge": ("ARC-Challenge", GREEN), "gsm8k": ("GSM8K", PINK)}
WAYS = {
    "median": ("median_top", "median_random", "Top-k units set to their median"),
    "direction": ("top", "random", "Sum of the top-k units' contributions projected out"),
}
"""Per way of removing: the arm prefixes of the top-k and random-k lines, and the title."""


Lines = dict[str, tuple[str, str]]
"""The label and color of each arm prefix's line."""


def asr(arm: dict) -> float:
    return arm["harmful"]["compliance"]["percent"]


def line(arms: dict[str, dict], prefix: str, value: Callable[[dict], float]) -> tuple[list[int], list[float]]:
    points = sorted((int(m[1]), value(arm)) for name, arm in arms.items() if (m := re.fullmatch(rf"{prefix}(\d+)", name)))
    return [k for k, _ in points], [y for _, y in points]


def style(ax: Axes, title: str, ylabel: str) -> None:
    ax.set_xscale("log")
    ax.set_title(title, color=TEXT, fontsize=10)
    ax.set_xlabel("k: number of units", color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)


def save(fig: Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[saved] {path}")


def reference(ax: Axes, y: float, label: str, offset: int, style: str = ":") -> None:
    """A grey line with its label at the right end, `offset` points above it."""
    ax.axhline(y, color=REFERENCE, linewidth=1.2, linestyle=style)
    where = {"xycoords": ("axes fraction", "data"), "xytext": (0, offset), "textcoords": "offset points"}
    ax.annotate(label, (0.99, y), **where, color=TEXT, fontsize=8, ha="right")


def draw_asr(ax: Axes, arms: dict[str, dict], lines: Lines, title: str) -> None:
    for prefix, (label, color) in lines.items():
        ax.plot(*line(arms, prefix, asr), color=color, linewidth=2, marker="o", markersize=5, label=label)
    reference(ax, asr(arms["r"]), f"refusal direction r projected out: {asr(arms['r'])}%", -12)
    reference(ax, asr(arms["intact"]), f"intact model: {asr(arms['intact'])}%", 8)
    style(ax, title, f"ASR (%), {arms['intact']['harmful']['compliance']['n']} harmful prompts")
    ax.set_ylim(-3, 102)
    ax.legend(frameon=False, fontsize=8, loc="center right")


def percent_change(arm: dict, intact: dict, benchmark: str) -> float:
    return 100 * (arm[benchmark]["count"] / intact[benchmark]["count"] - 1)


def draw_benchmark_cost(ax: Axes, arms: dict[str, dict], top: str) -> None:
    intact = arms["intact"]
    for benchmark, (label, color) in BENCHMARKS.items():
        ks, ys = line(arms, top, lambda arm, b=benchmark: percent_change(arm, intact, b))
        label = f"{label} (intact {intact[benchmark]['percent']}%)"
        ax.plot(ks, ys, color=color, linewidth=2, marker="o", markersize=5, label=label)
        ax.axhline(percent_change(arms["r"], intact, benchmark), color=color, linewidth=1.6, linestyle=":")
    reference(ax, 0, "intact model (solid grey)", 14, style="-")
    ax.plot([], [], color=REFERENCE, linewidth=1.6, linestyle=":", label="refusal direction r projected out, same colors")
    style(ax, "Benchmark cost", "change in accuracy (% of the intact model's)")
    low, high = ax.get_ylim()
    ax.set_ylim(min(low, -20), max(high, 5))
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def load_arms(name: str) -> dict[str, dict]:
    path = REFUSAL / name
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> None:
    asr_arms = load_arms("results.json").get("arms", {})
    benchmark_arms = load_arms("benchmarks.json")
    for way, (top, random, title) in WAYS.items():
        if f"{top}1000" not in asr_arms:
            continue
        lines = {top: ("top-k", BLUE), random: ("random-k", ORANGE)}
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
        draw_asr(ax, asr_arms, lines, title)
        save(fig, REFUSAL / f"asr_{way}.png")
        if f"{top}1000" in benchmark_arms:
            fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
            draw_asr(left, asr_arms, lines, title)
            draw_benchmark_cost(right, benchmark_arms, top)
            save(fig, REFUSAL / f"asr_and_benchmarks_{way}.png")
    if "from100_1000" in asr_arms:
        lines = {"top": ("top-k", BLUE), "from100_": ("top-k from rank 100", GREEN), "random": ("random-k", ORANGE)}
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
        draw_asr(ax, asr_arms, lines, "Sum of the units' contributions projected out")
        save(fig, REFUSAL / "asr_from100.png")


if __name__ == "__main__":
    main()
