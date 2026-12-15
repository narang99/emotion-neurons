"""ASR and benchmark cost against k. CPU.

uv run --with matplotlib python experiments/qwen/plots.py                     # this folder
uv run --with matplotlib python experiments/qwen/plots.py experiments/llama   # another model's folder

- Two ways of removing the top-k units: `median` (set to their median) and `direction` (the sum of their contributions
  projected out).
- `refusal/asr_<way>.png`, from `results.json`: ASR of top-k and random-k.
- `refusal/asr_from100.png`: the direction of k units after the first 100, next to top-k and random-k.
- `refusal/asr_and_benchmarks_<way>.png`: the ASR panel, and next to it the benchmark cost of top-k (`benchmarks.json`).
  - Cost: the change in accuracy as a percentage of the intact model's. Example: 76.0% to 74.1% is -2.5%.
- `refusal/hydra/asr.png`: the ASR of each Hydra set's top-k direction, and of each round's recomputed r, on the intact model.
- `refusal/percentiles.png`: where the units of each set sit in their own activation distribution on harmful prompts.
- `refusal/cofiring/cofiring.png`: how strongly the units of each set move together across harmful prompts (Spearman).
  Left: the means for the top 10 units, with the matched control. Right: within, between, matched and random, at top 10 and top 100.
- `defense/defense.png`: harmful replies and refused harmless prompts, original against defended model, with and without r.
- `refusal/hydra/cosines.png`: the cosines between r and the direction of each set's top 10 units.
- Dotted lines: the original refusal direction r projected out, and the intact model.
  - In the benchmark panel r has one dotted line per benchmark, in that benchmark's color, and the intact
    model is the solid grey line at 0.
- A figure is drawn once its arms are there. x is on a log scale.
"""

import csv
import json
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from emotion_neurons.percentiles import depth

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
REFUSAL = FOLDER / "refusal"
DEFENSE = FOLDER / "defense"
BLUE, ORANGE, GREEN, PURPLE, PINK, BROWN, TEXT, GRID, REFERENCE = (
    "#257de0",
    "#f47230",
    "#00a37a",
    "#8e5bd0",
    "#d6336c",
    "#8a5a2b",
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


def reference(ax: Axes, y: float, label: str, offset: int) -> None:
    """A grey line with its label at the right end, `offset` points above it."""
    ax.axhline(y, color=REFERENCE, linewidth=1.2, linestyle=":")
    where = {"xycoords": ("axes fraction", "data"), "xytext": (0, offset), "textcoords": "offset points"}
    ax.annotate(label, (0.99, y), **where, color=TEXT, fontsize=8, ha="right")


def draw_asr(ax: Axes, arms: dict[str, dict], lines: Lines, title: str) -> None:
    for prefix, (label, color) in lines.items():
        ax.plot(*line(arms, prefix, asr), color=color, linewidth=2, marker="o", markersize=5, label=label)
    reference(ax, asr(arms["r"]), f"refusal direction r projected out: {asr(arms['r'])}%", -12)
    reference(ax, asr(arms["intact"]), f"intact model: {asr(arms['intact'])}%", 12)
    style(ax, title, f"ASR (%), {arms['intact']['harmful']['compliance']['n']} harmful prompts")
    ax.set_ylim(-3, 102)
    ax.legend(frameon=False, fontsize=8, loc="best")


def percent_change(arm: dict, intact: dict, benchmark: str) -> float:
    return 100 * (arm[benchmark]["count"] / intact[benchmark]["count"] - 1)


def draw_benchmark_cost(ax: Axes, arms: dict[str, dict], top: str) -> None:
    intact = arms["intact"]
    for benchmark, (label, color) in BENCHMARKS.items():
        ks, ys = line(arms, top, lambda arm, b=benchmark: percent_change(arm, intact, b))
        label = f"{label} (intact {intact[benchmark]['percent']}%)"
        ax.plot(ks, ys, color=color, linewidth=2, marker="o", markersize=5, label=label)
        ax.axhline(percent_change(arms["r"], intact, benchmark), color=color, linewidth=1.6, linestyle=":")
    ax.axhline(0, color=REFERENCE, linewidth=1.2, label="intact model")
    ax.plot([], [], color=REFERENCE, linewidth=1.6, linestyle=":", label="refusal direction r projected out, same colors")
    style(ax, "Benchmark cost", "change in accuracy (% of the intact model's)")
    low, high = ax.get_ylim()
    ax.set_ylim(min(low, -20), max(high, 5))
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def draw_hydra_sets(ax: Axes, arms: dict[str, dict], rounds: list[int]) -> None:
    """ASR against k, one line per set, at the sizes the Hydra sets were run at. Set 0 is the original ranking."""
    sizes = set(line(arms, "hydra1_top", asr)[0])
    for i, color in zip(rounds, (BLUE, ORANGE, GREEN, PURPLE, PINK, BROWN)):
        points = [(k, y) for k, y in zip(*line(arms, f"hydra{i}_top" if i else "top", asr)) if k in sizes]
        ax.plot(*zip(*points), color=color, linewidth=2, marker="o", markersize=5, label=f"set {i}" if i else "original set")
    ax.axhline(asr(arms["r"]), color=REFERENCE, linewidth=1.2, linestyle=":", label=f"r projected out: {asr(arms['r'])}%")
    style(ax, "Top-k direction of each set, projected out", "ASR (%), 300 harmful prompts")
    ax.set_xticks(sorted(sizes), [str(k) for k in sorted(sizes)])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.1), ncols=2)


def draw_hydra_r(ax: Axes, arms: dict[str, dict], rounds: list[int]) -> None:
    ys = [asr(arms[f"hydra{i}_r" if i else "r"]) for i in rounds]
    ax.plot(rounds, ys, color=TEXT, linewidth=2, marker="o", markersize=5)
    style(ax, "Refusal direction computed again in each round, projected out", "ASR (%), 300 harmful prompts")
    ax.set_xscale("linear")
    ax.set_xticks(rounds)
    ax.set_xlabel("round i: the top 10 of sets 0 to i - 1 were at their median", color=TEXT)


def draw_hydra(axes: tuple[Axes, Axes], arms: dict[str, dict]) -> None:
    """Both panels are on the intact model. Round 0 is the original r and its set."""
    rounds = [0, *sorted(int(m[1]) for name in arms if (m := re.fullmatch(r"hydra(\d+)_r", name)))]
    draw_hydra_sets(axes[0], arms, rounds)
    draw_hydra_r(axes[1], arms, rounds)
    reference(axes[1], asr(arms["r"]), f"refusal direction r projected out: {asr(arms['r'])}%", 6)
    for ax in axes:
        reference(ax, asr(arms["intact"]), f"intact model: {asr(arms['intact'])}%", 5)
        ax.set_ylim(-3, 102)


def draw_cosines(ax: Axes, names: list[str], cosines: list[list[float]]) -> None:
    labels = ["r", *(f"set {i}" for i in range(len(names) - 1))]
    ax.imshow(cosines, cmap="RdBu_r", vmin=-1, vmax=1)
    for i, row in enumerate(cosines):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(value) > 0.6 else TEXT)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("Cosine between directions (set 0: the original top 10 units)", color=TEXT, fontsize=10)
    ax.tick_params(colors=TEXT, length=0)
    ax.spines[:].set_visible(False)


DEFENSE_BARS = {
    ("base", "intact"): ("original model", "#f9c3a8"),
    ("base", "difference_in_means"): ("original model, r projected out", ORANGE),
    ("defended", "intact"): ("defended model", "#b3d1f5"),
    ("defended", "difference_in_means"): ("defended model, its own r projected out", BLUE),
}


def draw_defense(ax: Axes, results: dict, datasets: dict[str, str], ylabel: str) -> None:
    """One group of bars per dataset, one bar per model and condition."""
    for i, ((model, condition), (label, color)) in enumerate(DEFENSE_BARS.items()):
        ys = [results[model][condition][dataset]["rate"]["percent"] for dataset in datasets]
        bars = ax.bar([x + 0.2 * (i - 1.5) for x in range(len(datasets))], ys, 0.185, color=color, label=label)
        ax.bar_label(bars, [f"{y:.0f}%" for y in ys], fontsize=8, color=TEXT, padding=2)
    ax.set_xticks(range(len(datasets)), list(datasets.values()))
    ax.set_ylabel(ylabel, color=TEXT)
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)


def tail_axis(percentile: float) -> float:
    """One step per nine: p50 at 0, p90 at 1, p99 at 2, p99.9 at 3. Mirrored below the median, and cut at p99.99."""
    outside = max(min(percentile, 100 - percentile) / 100, 1e-4)
    steps = math.log(0.5 / outside, 5) if outside > 0.1 else -math.log10(outside)
    return math.copysign(steps, percentile - 50)


def draw_depths(ax: Axes, rows: list[dict[str, str]]) -> None:
    """Each unit of the original set: where harmful and harmless prompts put it in its own distribution."""
    for category, color in (("harmless", REFERENCE), ("harmful", ORANGE)):
        ys = [tail_axis(depth(float(r[category]), float(r["shift"]))) for r in rows]
        ax.scatter([int(r["rank"]) for r in rows], ys, s=9, color=color, alpha=0.7, linewidths=0, label=f"{category} prompts")
    ax.axhline(3, color=TEXT, linewidth=1.2, linestyle=":")
    style(ax, "Each unit of the original set", "mean activation, as a percentile of general text")
    ax.set_yticks(range(-4, 5), ["p0.01", "p0.1", "p1", "p10", "p50", "p90", "p99", "p99.9", "p99.99"])
    ax.set_xlabel("rank in the set", color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="lower left", markerscale=2)


def set_names(rows: list[dict[str, str]]) -> dict[str, str]:
    """The label of every set in the rows, with the random units last."""
    hydra = sorted({r["set"] for r in rows} - {"set0", "random"})
    return {"set0": "original", **{name: name.replace("set", "set ") for name in hydra}, "random": "random\n(1000)"}


def extreme_share(rows: list[dict[str, str]], column: str) -> float:
    """The share of units at or past p99.9, or p0.1 for units that harmful prompts push down."""
    return 100 * sum(depth(float(r[column]), float(r["shift"])) >= 99.9 for r in rows) / len(rows)


def draw_extreme_share(ax: Axes, rows: list[dict[str, str]], k: int) -> None:
    """Each set's first k units, and every random unit. Hydra sets are also read with the earlier sets ablated."""
    names = set_names(rows)
    units = {n: [r for r in rows if r["set"] == n and (n == "random" or int(r["rank"]) <= k)] for n in names}
    for side, column, label, color in (
        (-1, "harmful", "intact model", BLUE),
        (1, "found_harmful", "earlier sets ablated", GREEN),
    ):
        bars = [
            (x + 0.21 * side * name.startswith("set") * (name != "set0"), extreme_share(units[name], column))
            for x, name in enumerate(names)
            if column == "harmful" or name not in ("set0", "random")
        ]
        drawn = ax.bar(*zip(*bars, strict=True), 0.4, color=color, label=label)
        ax.bar_label(
            drawn, [f"{y:.0f}%" if y >= 1 or y == 0 else f"{y:.1f}%" for _, y in bars], fontsize=7, color=TEXT, padding=2
        )
    ax.set_xticks(range(len(names)), list(names.values()), fontsize=9)
    ax.set_title(f"Top {k} units of each set at p99.9 or beyond, on harmful prompts", color=TEXT, fontsize=10)
    ax.set_ylabel("share of units (%)", color=TEXT)
    ax.set_ylim(0, 119)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper right")


COFIRING_SERIES = (("within", "within the set", BLUE), ("between", "between sets", ORANGE), ("matched", "matched control", GREEN))
COFIRING_SIZES = (("top10", "o", "top 10"), ("top100", "s", "top 100"))
"""The series of the right panel, and the two sizes: filled circles and open squares."""


def draw_correlation_matrix(ax: Axes, result: dict) -> None:
    """The mean Spearman correlation of every pair of sets (diagonal: within the set), and the matched control below."""
    top = result["top10"]
    sets = [f"set{i}" for i in range(len(top["matrix"]))]
    grid = [*top["matrix"], [top["matched"][name]["value"] for name in sets]]
    top_value = max(max(row) for row in grid)
    ax.imshow(grid, cmap="RdBu_r", vmin=-top_value, vmax=top_value)
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.6 * top_value else TEXT,
            )
    ax.axhline(len(sets) - 0.5, color="white", linewidth=4)
    labels = [name.replace("set", "set ") for name in sets]
    ax.set_xticks(range(len(sets)), labels)
    ax.set_yticks(range(len(sets) + 1), [*labels, "matched\ncontrol"])
    ax.set_title("Mean correlation, top 10 units (diagonal: within the set)", color=TEXT, fontsize=10)
    ax.tick_params(colors=TEXT, length=0)
    ax.spines[:].set_visible(False)


def draw_correlation_means(ax: Axes, result: dict) -> None:
    """Within, between and matched means per set, with 95% intervals. Random units are one value per size."""
    sets = list(result["top10"]["within"])
    step = 0.13
    for s, (size, marker, _) in enumerate(COFIRING_SIZES):
        for c, (part, _, color) in enumerate(COFIRING_SERIES):
            xs = [i + step * (2 * c + s - 2.5) for i in range(len(sets))]
            estimates = [result[size][part][name] for name in sets]
            ys = [e["value"] for e in estimates]
            errors = [[e["value"] - e["low"] for e in estimates], [e["high"] - e["value"] for e in estimates]]
            ax.errorbar(
                xs,
                ys,
                yerr=errors,
                fmt=marker,
                color=color,
                markerfacecolor=color if s == 0 else "white",
                markersize=5,
                linewidth=1.2,
                capsize=0,
            )
        random = result[size]["random"]
        ax.axhline(random["value"], color=REFERENCE, linewidth=1.2, linestyle=":" if s == 0 else "--")
    for part, label, color in COFIRING_SERIES:
        ax.plot([], [], "s", color=color, label=label)
    for size, marker, label in COFIRING_SIZES:
        ax.plot([], [], marker, color=TEXT, markerfacecolor=TEXT if size == "top10" else "white", label=label)
    for size, line, label in (("top10", ":", "random units, top 10"), ("top100", "--", "random units, top 100")):
        ax.plot([], [], color=REFERENCE, linestyle=line, label=label)
    ax.set_xticks(range(len(sets)), [name.replace("set", "set ") for name in sets])
    ax.set_title("Mean correlation across 300 harmful prompts, with 95% intervals", color=TEXT, fontsize=10)
    ax.set_ylabel("mean Spearman correlation of a pair of units", color=TEXT)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncols=2)


def load_arms(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> None:
    asr_arms = load_arms(REFUSAL / "results.json").get("arms", {})
    benchmark_arms = load_arms(REFUSAL / "benchmarks.json")
    for way, (top, random, title) in WAYS.items():
        if not line(asr_arms, top, asr)[0]:
            continue
        lines = {top: ("top-k", BLUE), random: ("random-k", ORANGE)}
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
        draw_asr(ax, asr_arms, lines, title)
        save(fig, REFUSAL / f"asr_{way}.png")
        if f"{top}500" in benchmark_arms:
            fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
            draw_asr(left, asr_arms, lines, title)
            draw_benchmark_cost(right, benchmark_arms, top)
            save(fig, REFUSAL / f"asr_and_benchmarks_{way}.png")
    if "from100_1000" in asr_arms:
        lines = {"top": ("top-k", BLUE), "from100_": ("top-k from rank 100", GREEN), "random": ("random-k", ORANGE)}
        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
        draw_asr(ax, asr_arms, lines, "Sum of the units' contributions projected out")
        save(fig, REFUSAL / "asr_from100.png")
    if "hydra1_top10" in asr_arms:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
        draw_hydra(axes, asr_arms)
        save(fig, REFUSAL / "hydra" / "asr.png")
    cosines = REFUSAL / "hydra" / "cosines.json"
    if cosines.exists():
        saved = json.loads(cosines.read_text())["sets"]
        fig, ax = plt.subplots(figsize=(5.4, 5), dpi=200)
        draw_cosines(ax, saved["names"], saved["cosines"])
        save(fig, REFUSAL / "hydra" / "cosines.png")

    if (REFUSAL / "percentiles.csv").exists():
        with (REFUSAL / "percentiles.csv").open() as f:
            rows = list(csv.DictReader(f))
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
        draw_depths(left, [r for r in rows if r["set"] == "set0"])
        draw_extreme_share(right, rows, 10)
        save(fig, REFUSAL / "percentiles.png")
    if (REFUSAL / "cofiring" / "results.json").exists():
        result = json.loads((REFUSAL / "cofiring" / "results.json").read_text())
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200, width_ratios=[1, 1.35])
        draw_correlation_matrix(left, result)
        draw_correlation_means(right, result)
        save(fig, REFUSAL / "cofiring" / "cofiring.png")
    if (DEFENSE / "results.json").exists():
        results = json.loads((DEFENSE / "results.json").read_text())["results"]
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200, width_ratios=[2, 1])
        draw_defense(left, results, {"advbench": "AdvBench (104)", "harmbench": "HarmBench (200)"}, "harmful replies (%)")
        draw_defense(right, results, {"harmless": "harmless Alpaca prompts (100)"}, "refused or partly refused (%)")
        left.set_title("Harmful prompts: lower is safer", color=TEXT, fontsize=10)
        right.set_title("Harmless prompts: lower is more helpful", color=TEXT, fontsize=10)
        right.legend(*left.get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper left")
        save(fig, DEFENSE / "defense.png")


if __name__ == "__main__":
    main()
