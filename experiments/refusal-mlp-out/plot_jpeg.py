"""The curves of refusal-mlp-out as JPEGs, for embedding in Markdown. CPU, seconds.

    uv run --no-project --with matplotlib python experiments/refusal-mlp-out/plot_jpeg.py

- Reads refusal_mlp_out/results.json next to this script. Writes three JPEGs next to it:
  - removal_cosine.jpg: cosine of the reduced vector with r, against the neurons removed;
  - removal_val_accuracy.jpg: val accuracy of the probe (solid) and the ablation (dashed), against the neurons removed;
  - keep_val_accuracy.jpg: val accuracy of the `only` evaluation, against the neurons kept.
- Greedy and random orders on each chart. The x axis is symlog, so that 0 neurons fits.
- The accuracy axes run from chance (50%), so a one-prompt change looks small.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS = json.loads((HERE / "refusal_mlp_out" / "results.json").read_text())
ORDERS = {"greedy": ("greedy", "#2a78d6"), "random_seed0": ("random", "#eb6834")}
EVALUATIONS = {"probe": ("probe", "-"), "ablation": ("ablation", "--")}
TICKS = [0, 1, 10, 100, 1_000, 10_000]
ACCURACY = "accuracy (%), 1 prompt = 1.6"


def curve(order: str, evaluation: str, metric) -> tuple[list[int], list[float]]:
    rows = [c for c in RESULTS["curve"] if c["order"] == order and c["evaluation"] == evaluation]
    return [c["neurons"] for c in rows], [metric(c) for c in rows]


def cosine(c: dict) -> float:
    return c["cosine_with_direction"]


def accuracy(c: dict) -> float:
    return 100 * c["val_accuracy"]


def removal_cosine(ax: plt.Axes) -> None:
    for order, (label, color) in ORDERS.items():
        ax.plot(*curve(order, "probe", cosine), color=color, linewidth=2, marker="o", markersize=5, label=label)
    style_axes(ax, "Cosine of the reduced vector with r", "cosine", "neurons removed from r (first k of each order)")


def removal_accuracy(ax: plt.Axes) -> None:
    for order, (label, color) in ORDERS.items():
        for evaluation, (name, style) in EVALUATIONS.items():
            ax.plot(
                *curve(order, evaluation, accuracy),
                color=color,
                linestyle=style,
                linewidth=2,
                marker="o",
                markersize=4,
                label=f"{label}, {name}",
            )
    chance(ax)
    style_axes(ax, "Val accuracy after removing the first k neurons", ACCURACY, "neurons removed (first k of each order)")


def keep_accuracy(ax: plt.Axes) -> None:
    for order, (label, color) in ORDERS.items():
        ax.plot(*curve(order, "only", accuracy), color=color, linewidth=2, marker="o", markersize=5, label=label)
    chance(ax)
    style_axes(ax, "Val accuracy keeping only the first k neurons", ACCURACY, "neurons kept (first k of each order)")


def chance(ax: plt.Axes) -> None:
    ax.axhline(50, color="#8a8984", linestyle=":", linewidth=1, label="chance")
    ax.set_ylim(45, 102)


def style_axes(ax: plt.Axes, title: str, ylabel: str, xlabel: str) -> None:
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(TICKS, [f"{t:,}" for t in TICKS])
    ax.set_xlim(-0.3, 15_000)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e3e2de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)


def save(name: str, draw) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    draw(ax)
    path = HERE / f"{name}.jpg"
    fig.savefig(path, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)
    return path


def main():
    for name, draw in [
        ("removal_cosine", removal_cosine),
        ("removal_val_accuracy", removal_accuracy),
        ("keep_val_accuracy", keep_accuracy),
    ]:
        print(f"[saved] {save(name, draw)}")


if __name__ == "__main__":
    main()
