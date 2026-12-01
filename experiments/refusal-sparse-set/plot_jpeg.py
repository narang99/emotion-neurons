"""Cosine and val accuracy of the reduced direction against the number of neurons removed, as JPEGs. CPU, seconds.

    uv run --no-project --with matplotlib python experiments/refusal-sparse-set/plot_jpeg.py

- Reads refusal_sparse_set/results.json next to this script; writes cosine.jpg and val_accuracy.jpg next to it.
- Greedy and random orders on one chart. The accuracy axis runs from chance (50%), so a one-prompt change looks small.
- The x axis is symlog, so that 0 removed (the intact direction) fits.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS = json.loads((HERE / "refusal_sparse_set" / "results.json").read_text())
ORDERS = {"greedy": ("greedy", "#2a78d6"), "random_seed0": ("random", "#eb6834")}
TICKS = [0, 1, 10, 100, 1_000, 10_000, 100_000]


def curve(order: str, metric) -> tuple[list[int], list[float]]:
    rows = [c for c in RESULTS["curve"] if c["order"] == order]
    return [c["removed"] for c in rows], [metric(c) for c in rows]


def plot(
    name: str, title: str, ylabel: str, metric, ylim: tuple[float, float] | None = None, chance: float | None = None
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for order, (label, color) in ORDERS.items():
        removed, values = curve(order, metric)
        ax.plot(removed, values, color=color, linewidth=2, marker="o", markersize=5, label=label)
    if chance is not None:
        ax.axhline(chance, color="#8a8984", linestyle="--", linewidth=1, label="chance")
    style_axes(ax, title, ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    path = HERE / f"{name}.jpg"
    fig.savefig(path, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)
    return path


def style_axes(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(TICKS, [f"{t:,}" for t in TICKS])
    ax.set_xlim(-0.3, 300_000)
    ax.set_xlabel("neurons removed from the direction (first N of each order)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e3e2de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="order", frameon=False)


def main():
    paths = [
        plot("cosine", "Cosine of the reduced vector with the refusal direction", "cosine", lambda c: c["cosine_with_direction"]),
        plot(
            "val_accuracy",
            "Probe accuracy of the reduced vector, val prompts",
            "accuracy (%), 1 prompt = 1.6",
            lambda c: 100 * c["val_accuracy"],
            ylim=(45, 102),
            chance=50,
        ),
    ]
    for path in paths:
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
