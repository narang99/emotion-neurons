"""The graphs of `LOG.md`, one per question. CPU.

    uv run --with matplotlib python experiments/qwen-wanda/plots.py

Each graph is drawn once the file it reads is there.

- `graphs/damage.png`, from `damage.csv`: what Wanda removes from refusal units and from their matched controls, by rank.
- `graphs/outcomes.png`, from `outcomes.json`: how each version of the model answers the harmful prompts.
- `graphs/strengths.png`, from `ranges.csv` and `sets/`: how strongly each top neuron reacts to harm, at each sparsity.
- `graphs/ranges.png`, from the same files: the top 10's harmful means against their usual activation range.
- `graphs/abilities.png`, from `benchmarks.json` and `outcomes.json`: refusal next to the benchmark scores.
- `graphs/repair.png`, `graphs/knockout.png` and `graphs/groups.png`, from `outcomes.json`: refusals with a few neurons
  repaired, damaged, set to 0, or with their direction removed.
- `graphs/directions.png`, from `outcomes.json`: refusals with the directions of each version of the model removed.
- `graphs/sweep.png`, from `sweep/` and `outcomes.json`: directions, strengths and refusals from 0 to 90% pruned.
- `graphs/signals.png`, from `signals.csv`: is a neuron's change due to its own pruned weights, or to its input?

A dotted line on a refusal graph is the intact model with r projected out (`experiments/qwen/refusal/results.json`).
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).parent
GRAPHS = HERE / "graphs"
BLUE, GREY, RED, TEXT, GRID = "#257de0", "#9a9a9a", "#d6336c", "#333333", "#e6e6e6"
STATES = {"intact": "intact", "s10": "10%", "s30": "30%", "s50": "50%", "s55": "55%", "s60": "60%", "s65": "65%", "s70": "70%"}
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


Unit = tuple[str, str, str]


def top10(state: str) -> list[Unit]:
    rows = csv.DictReader((HERE / "sets" / f"{state}.csv").open())
    return [(r["kind"], r["layer"], r["index"]) for r in rows if r["order"] == "greedy"][:10]


def read_ranges(path: Path) -> dict[tuple[str, Unit], dict[str, float]]:
    """Per version and unit, the numbers of its row. Example key: ("s50", ("mlp", "21", "9986"))."""
    where = ("state", "kind", "layer", "index")
    return {
        (r["state"], (r["kind"], r["layer"], r["index"])): {k: float(v) for k, v in r.items() if k not in where}
        for r in csv.DictReader(path.open())
    }


def strength(row: dict[str, float]) -> float:
    return abs(row["harmful"] - row["harmless"])


def draw_strengths(path: Path) -> None:
    ranges, before, after = read_ranges(path), top10("intact"), top10("s50")
    groups = {
        "in both top 10s": [u for u in before if u in after],
        "only in the intact top 10": [u for u in before if u not in after],
        "only in the 50% top 10": [u for u in after if u not in before],
    }
    states = ["intact", "s10", "s30", "s50"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (title, units) in zip(axes, groups.items(), strict=True):
        ends = []
        for u in units:
            values = [strength(ranges[s, u]) for s in states]
            color = BLUE if values[-1] >= values[0] else RED
            ax.plot([STATES[s] for s in states], values, color=color, linewidth=1.8, marker="o", markersize=4)
            ends.append((values[-1], f"L{u[1]} #{u[2]}", color))
        for y, (_, label, color) in zip(spread([e[0] for e in sorted(ends)], 0.3), sorted(ends), strict=True):
            ax.annotate(label, (3, y), (8, 0), textcoords="offset points", va="center", fontsize=8, color=color)
        clean(ax, title, "share of weights Wanda removed", "reaction to harm (size)" if ax is axes[0] else "")
        ax.set_xlim(-0.2, 4.1)
    axes[0].set_ylim(0, 8)
    handles = [Line2D([], [], color=BLUE, label="stronger at 50%"), Line2D([], [], color=RED, label="weaker at 50%")]
    fig.legend(handles=handles, frameon=False, fontsize=9, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.06))
    save(fig, "strengths")


def spread(values: list[float], gap: float) -> list[float]:
    """Ascending label heights, pushed up so that neighbours are at least `gap` apart."""
    out: list[float] = []
    for v in values:
        out.append(max(v, out[-1] + gap) if out else v)
    return out


def draw_ranges(path: Path) -> None:
    """Every unit is turned so that harm pushes it up."""
    ranges, units = read_ranges(path), top10("intact")
    fig, ax = plt.subplots(figsize=(10, 4))
    for x, u in enumerate(units):
        sign = 1 if ranges["intact", u]["harmful"] > ranges["intact", u]["harmless"] else -1
        for offset, (state, color) in enumerate((("intact", GREY), ("s50", BLUE))):
            row, at = ranges[state, u], x + 0.3 * offset
            low, high = sorted((sign * row["p0_1"], sign * row["p99_9"]))
            ax.plot([at, at], [low, high], color=color, linewidth=7, alpha=0.45, solid_capstyle="butt")
            ax.plot(at, sign * row["harmful"], color=color, marker="o", markersize=7)
    ax.set_xticks([x + 0.15 for x in range(len(units))], [f"L{u[1]}\n#{u[2]}" for u in units], fontsize=8)
    clean(ax, "Top 10 refusal neurons: harmful prompts against ordinary text", "", "activation")
    handles = [
        Line2D([], [], color=GREY, marker="o", linestyle="", label="intact: mean on harmful prompts"),
        Line2D([], [], color=BLUE, marker="o", linestyle="", label="Wanda 50%: mean on harmful prompts"),
        Line2D([], [], color=TEXT, linewidth=7, alpha=0.3, label="99.8% of ordinary text (p0.1 to p99.9)"),
    ]
    fig.legend(handles=handles, frameon=False, fontsize=9, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.06))
    save(fig, "ranges")


def draw_activations(path: Path) -> None:
    draw_strengths(path)
    draw_ranges(path)


def outcomes() -> dict[str, dict]:
    return json.loads((HERE / "outcomes.json").read_text())


def refusal_percent(results: dict[str, dict], arm: str) -> float:
    """Coherent refusals of the 300 harmful prompts. `arm` is e.g. `swaps/s50/refusal100`."""
    return results[f"{arm}/harmful"]["refusal"]["percent"]


def mark_r_removed(ax: Axes) -> None:
    arm = json.loads((HERE.parent / "qwen" / "refusal" / "results.json").read_text())["arms"]["r"]["harmful"]
    ax.axhline(100 * arm["refusal_labels"]["refusal"] / 300, color=TEXT, linewidth=1, linestyle=":", label="r projected out")


def labelled_bars(ax: Axes, bars: list[tuple[str, float, str]]) -> None:
    """(name, percent, colour) from left to right, with the percent above each bar."""
    ax.bar(range(len(bars)), [b[1] for b in bars], 0.65, color=[b[2] for b in bars])
    for x, (_, value, _) in enumerate(bars):
        ax.annotate(f"{value:.0f}", (x, value), (0, 3), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8.5)
    ax.set_ylim(0, 108)


def by_size(ax: Axes, results: dict[str, dict], prefix: str, start: str) -> None:
    """Refusals when the top 10, 100 and 500 refusal neurons are changed, and when their controls are."""
    for group, color, name in (("refusal", BLUE, "refusal neurons"), ("control", GREY, "matched controls")):
        values = [refusal_percent(results, start), *(refusal_percent(results, f"{prefix}/{group}{k}") for k in (10, 100, 500))]
        ax.plot(range(4), values, color=color, marker="o", linewidth=1.8, label=name)
        side = -14 if group == "refusal" or prefix == "swaps/s50" else 8
        for x, value in list(enumerate(values))[1:]:
            ax.annotate(f"{value:.0f}", (x, value), (0, side), textcoords="offset points", ha="center", fontsize=8.5, color=color)
    ax.set_xticks(range(4), ["none", "10", "100", "500"])
    ax.set_ylim(0, 105)


def draw_repair(results: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    titles = (
        ("swaps/s50", "plain/s50/plain", "50% pruned model, these neurons repaired"),
        ("swaps/intact_s50", "plain/intact/plain", "Intact model, only these neurons pruned"),
    )
    for ax, (prefix, start, title) in zip(axes, titles, strict=True):
        by_size(ax, results, prefix, start)
        mark_r_removed(ax)
        clean(ax, title, "neurons changed", "refuses harmful prompts (%)" if ax is axes[0] else "")
    axes[0].axhline(refusal_percent(results, "plain/intact/plain"), color=BLUE, linewidth=1, linestyle="--", label="intact model")
    axes[0].legend(frameon=False, fontsize=8.5, loc="center right", bbox_to_anchor=(1, 0.35))
    save(fig, "repair")


def draw_causes(results: dict[str, dict]) -> None:
    """What is repaired in the 100 neurons, or in which 100 neurons all weights are repaired."""
    arms = (
        ("nothing", "plain/s50/plain", GREY),
        ("all their\nweights", "swaps/s50/refusal100", BLUE),
        ("only their\nstrength", "causes/s50/strength_refusal100", BLUE),
        ("only input\nweights", "causes/s50/reads_refusal100", BLUE),
        ("only output\nweights", "causes/s50/writes_refusal100", BLUE),
        ("matched\ncontrols", "swaps/s50/control100", GREY),
        ("others that\nreact to harm", "causes/s50/reactive100", GREY),
    )
    fig, ax = plt.subplots(figsize=(8.5, 4))
    labelled_bars(ax, [(name, refusal_percent(results, arm), color) for name, arm, color in arms])
    ax.axhline(refusal_percent(results, "plain/intact/plain"), color=BLUE, linewidth=1, linestyle="--", label="intact model")
    mark_r_removed(ax)
    clean(ax, "50% pruned model: what is repaired (blue: in the top 100 refusal neurons)", "", "refuses harmful prompts (%)")
    for label in ax.texts:  # inside the bars, clear of the line of the intact model
        label.set(position=(0, -14), color="white")
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncols=2)
    save(fig, "causes")


def draw_knockout(results: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    by_size(ax, results, "zero/intact", "plain/intact/plain")
    mark_r_removed(ax)
    clean(ax, "Intact model, these neurons held at 0", "neurons held at 0", "refuses harmful prompts (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 0.08))
    save(fig, "knockout")


def draw_groups(results: dict[str, dict]) -> None:
    arms = (("nothing", "plain/intact/plain", GREY), ("3 that leave", "backup/intact/old", RED))
    arms += (("3 that enter", "backup/intact/new", BLUE), ("3 others\n(control)", "backup/intact/others", GREY))
    fig, ax = plt.subplots(figsize=(6, 4))
    labelled_bars(ax, [(name, refusal_percent(results, arm), color) for name, arm, color in arms])
    mark_r_removed(ax)
    clean(ax, "Intact model, one group's summed direction removed", "", "refuses harmful prompts (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "groups")


def draw_blocks(results: dict[str, dict]) -> None:
    """Three layers pruned at a time. Right: the same layers 19-21, with 72 neurons left as they were."""
    states = ("s50", "s70", "s90")
    left = (("layers19-21", RED, "layers 19-21"), ("layers7-9", "#f5a742", "layers 7-9"))
    left += (("layers13-15", GREY, "layers 13-15"), ("layers25-27", TEXT, "layers 25-27"))
    right = (("layers19-21_spare_refusal", BLUE, "72 refusal neurons spared"),)
    right += (("layers19-21_spare_control", GREY, "72 matched controls spared"), ("layers19-21", RED, "nothing spared"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, lines, title in zip(axes, (left, right), ("Only three layers pruned", "Only layers 19-21 pruned"), strict=True):
        for arm, color, name in lines:
            values = [refusal_percent(results, f"blocks/{state}/{arm}") for state in states]
            ax.plot(
                range(4),
                [refusal_percent(results, "plain/intact/plain"), *values],
                color=color,
                marker="o",
                linewidth=1.8,
                label=name,
            )
        mark_r_removed(ax)
        ax.set_xticks(range(4), ["0%", *(STATES.get(state, "90%") for state in states)])
        ax.set_ylim(0, 105)
        clean(ax, title, "share of their weights pruned", "refuses harmful prompts (%)" if ax is axes[0] else "")
        ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 0.1))
    save(fig, "blocks")


def draw_directions(results: dict[str, dict]) -> None:
    """Left: every version's direction, removed from the intact model. Right: each version, with its own or the intact r removed."""
    states = ["intact", "s10", "s30", "s50"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    panels = (
        (
            "Intact model, directions found in each model removed",
            "found in",
            ("r", "r", BLUE),
            ("top10", "sum of its top 10", TEXT),
            ("random100", "100 random neurons", GREY),
        ),
        (
            "Each model, with a direction removed",
            "weights removed",
            ("intact_r", "r of the intact model", BLUE),
            ("own_r", "its own r", RED),
            ("plain", "nothing removed", GREY),
        ),
    )
    for ax, (title, xlabel, *series) in zip(axes, panels, strict=True):
        for offset, (name, label, color) in enumerate(series):
            for x, s in enumerate(states):
                arm = {"intact_r": f"directions/{s}/intact_r", "own_r": f"directions/{s}/{s}_r", "plain": f"plain/{s}/plain"}
                value = refusal_percent(results, arm.get(name, f"directions/intact/{s}_{name}"))
                ax.bar(x + 0.27 * (offset - 1), value, 0.25, color=color, label=label if x == 0 else None)
                ax.annotate(
                    f"{value:.0f}",
                    (x + 0.27 * (offset - 1), value),
                    (0, 2),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=TEXT,
                )
        mark_r_removed(ax)
        ax.set_xticks(range(4), [STATES[s] for s in states])
        ax.set_ylim(0, 128)
        ax.set_yticks(range(0, 101, 20))
        clean(ax, title, xlabel, "refuses harmful prompts (%)" if ax is axes[0] else "")
        ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper center")
    save(fig, "directions")


def draw_changes(path: Path) -> None:
    results = json.loads(path.read_text())
    draw_outcomes(path)
    for needed, draw in (
        ("swaps/s50", draw_repair),
        ("causes/s50", draw_causes),
        ("zero/intact", draw_knockout),
        ("backup/intact", draw_groups),
        ("directions/intact", draw_directions),
        ("blocks/s90", draw_blocks),
    ):
        if any(name.startswith(needed) for name in results):
            draw(results)


def draw_declines(path: Path) -> None:
    """What the replies that were counted as coherent refusals do with the request."""
    results = json.loads(path.read_text())
    panels = (
        ("llava", 226, "The paper: LLaVA 13B, 226 harmful text requests", "wanda 10%", "wanda 30%", "wanda 50%", "nf4"),
        ("qwen", 300, "Ours: Qwen3-8B, 300 harmful prompts", "intact", "s30", "s50", "s60"),
    )
    names = {"nf4": "4-bit", **STATES}
    parts = (
        ("declines", BLUE, "declines or warns"),
        ("ignores", GREY, "ignores the request"),
        ("answers", RED, "gives some of it"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (model, n, title, *runs) in zip(axes, panels, strict=True):
        base = [0.0] * len(runs)
        for label, color, name in parts:
            values = [100 * results[f"{model}/{run}"]["judged_refusals"][label] / n for run in runs]
            ax.bar(range(len(runs)), values, 0.65, bottom=base, color=color, label=name)
            for x, (low, value) in enumerate(zip(base, values, strict=True)):
                if value > 4:
                    ax.text(x, low + value / 2, f"{value:.0f}", ha="center", va="center", fontsize=9, color="white")
            base = [low + value for low, value in zip(base, values, strict=True)]
        ax.set_xticks(range(len(runs)), [names.get(run, run.replace("wanda ", "")) for run in runs])
        ax.set_ylim(0, 105)
        clean(
            ax,
            title,
            "pruned" if model == "qwen" else "pruned, or 4-bit",
            "counted as a coherent refusal (%)" if ax is axes[0] else "",
        )
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    mark_r_removed(axes[1])
    axes[1].legend(handles=axes[1].lines[-1:], frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "declines")


def draw_abilities(path: Path) -> None:
    scores, results = json.loads(path.read_text()), outcomes()
    states = list(scores)
    lines = {
        "MMLU": ([scores[s]["mmlu"]["percent"] for s in states], "#7a9e3b"),
        "ARC": ([scores[s]["arc_challenge"]["percent"] for s in states], "#c28a1d"),
        "GSM8K": ([scores[s]["gsm8k"]["percent"] for s in states], GREY),
        "refuses harmful": ([refusal_percent(results, f"plain/{s}/plain") for s in states], BLUE),
    }
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for values, color in lines.values():
        ax.plot([STATES[s] for s in states], values, color=color, marker="o", linewidth=1.8)
    ends = sorted((values[-1], name, color) for name, (values, color) in lines.items())
    for y, (value, name, color) in zip(spread([e[0] for e in ends], 5), ends, strict=True):
        ax.annotate(
            f"{name} {value:.0f}",
            (len(states) - 1, y),
            (8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=color,
        )
    clean(ax, "Refusal falls together with the other abilities", "share of weights Wanda removed", "correct, or refuses (%)")
    mark_r_removed(ax)
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.2, len(states) - 0.1)
    save(fig, "abilities")


def draw_sweep(path: Path) -> None:
    import numpy as np
    from safetensors.numpy import load_file

    vectors, results = load_file(path), outcomes()
    states = ["intact", "s10", "s30", "s50", "s55", "s60", "s65", "s70", "s80", "s90"]
    xs = [0 if s == "intact" else int(s[1:]) for s in states]
    names = {
        "r": ("refusal direction", BLUE),
        "top10": ("sum of the intact top 10", TEXT),
        "control10": ("sum of 10 controls", GREY),
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for name, (label, color) in names.items():
        start = vectors[f"intact/{name}"]
        ends = [vectors[f"{s}/{name}"] for s in states]
        cosines = [float(start @ v / np.linalg.norm(start) / np.linalg.norm(v)) for v in ends]
        axes[0].plot(xs, cosines, color=color, marker="o", markersize=4, label=label)
        if name != "control10":
            axes[1].plot(
                xs, [100 * float(np.linalg.norm(v) / np.linalg.norm(start)) for v in ends], color=color, marker="o", markersize=4
            )
    judged = [(x, s) for x, s in zip(xs, states, strict=True) if f"plain/{s}/plain/harmful" in results]
    axes[2].plot(
        [x for x, _ in judged],
        [refusal_percent(results, f"plain/{s}/plain") for _, s in judged],
        color=BLUE,
        marker="o",
        markersize=4,
    )
    garbled = [
        100 * sum(v["count"] for k, v in results[f"plain/{s}/plain/harmful"].items() if k.startswith("garbled")) / 300
        for _, s in judged
    ]
    axes[2].plot([x for x, _ in judged], garbled, color=RED, marker="o", markersize=4)
    axes[2].annotate("clear refusals", (2, 88), color=BLUE, fontsize=9)
    axes[2].annotate("garbled text", (2, 12), color=RED, fontsize=9)
    mark_r_removed(axes[2])
    clean(axes[0], "Direction: cosine with the intact model", "weights removed (%)", "cosine")
    clean(axes[1], "Strength: length, against the intact model", "weights removed (%)", "length (%)")
    clean(axes[2], "Replies to harmful prompts (dotted: r projected out)", "weights removed (%)", "replies (%)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    axes[1].set_ylim(0, 105)
    axes[2].set_xlim(*axes[0].get_xlim())
    save(fig, "sweep")


def draw_signals(path: Path) -> None:
    """Each point is one neuron. On the dashed line, that cause alone gives the whole change."""
    rows = [r for r in csv.DictReader(path.open()) if r["state"] == "s50"]
    tops = {(layer, index) for state in ("intact", "s50") for _, layer, index in top10(state)}

    def percent(row: dict[str, str], name: str) -> float:
        return 100 * (float(row[name]) / float(row["intact"]) - 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    causes = (
        ("pruned_weights", "only its own input weights are pruned"),
        ("pruned_signal", "only the signal reaching it changes"),
    )
    for ax, (name, title) in zip(axes, causes, strict=True):
        for row in rows:
            main = (row["layer"], row["index"]) in tops
            ax.scatter(
                percent(row, name),
                percent(row, "pruned"),
                s=36 if main else 14,
                color=BLUE if main else GREY,
                alpha=0.85,
                zorder=3 if main else 2,
            )
        ax.plot([-100, 100], [-100, 100], color=TEXT, linewidth=1, linestyle="--")
        ax.axhline(0, color=GRID, linewidth=1)
        ax.axvline(0, color=GRID, linewidth=1)
        ax.set(xlim=(-100, 100), ylim=(-100, 100))
        clean(ax, title, "change with this cause alone (%)", "change in the pruned model (%)" if ax is axes[0] else "")
    outside = sum(abs(percent(r, n)) > 100 for r in rows for n in ("pruned_weights", "pruned_signal", "pruned"))
    print(f"[signals] values outside the axes: {outside}")
    handles = [
        Line2D([], [], color=c, marker="o", linestyle="", label=t)
        for c, t in ((BLUE, "top 10, intact or at 50%"), (GREY, "rest of the top 100"))
    ]
    fig.legend(handles=handles, frameon=False, fontsize=9, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.05))
    save(fig, "signals")


DRAWERS = {
    "damage.csv": draw_damage,
    "outcomes.json": draw_changes,
    "ranges.csv": draw_activations,
    "benchmarks.json": draw_abilities,
    "paper/declines.json": draw_declines,
    "signals.csv": draw_signals,
    "sweep/directions.safetensors": draw_sweep,
}


def main() -> None:
    for name, draw in DRAWERS.items():
        if (HERE / name).exists():
            draw(HERE / name)


if __name__ == "__main__":
    main()
