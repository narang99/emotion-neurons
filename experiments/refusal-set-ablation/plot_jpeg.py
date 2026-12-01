"""Refusal rate against the number of top neurons mean-ablated in the model, as JPEGs. CPU, seconds.

    uv run --no-project --with matplotlib python experiments/refusal-set-ablation/plot_jpeg.py

- Reads refusal_set_ablation/results.json next to this script. Writes refusal_harmful.jpg.
- Harmless refusal is not plotted: it is 6.3% for every condition.
- Greedy and random orders on one chart. k = 0 is the intact model. The x axis is symlog, so that 0 fits.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS = json.loads((HERE / "refusal_set_ablation" / "results.json").read_text())
# random first and wider, so greedy stays visible on top where the two are equal.
ORDERS = {"random_seed0": ("random", "#eb6834", 4, 9), "greedy": ("greedy", "#2a78d6", 2, 5)}
TICKS = [0, 1, 10, 100, 1_000, 10_000]


def intact_rate(category: str) -> float:
    intact = next(c for c in RESULTS["conditions"] if c["condition"]["name"] == "intact")
    return 100 * intact["refusal_rates"][category]


def order_curve(order: str, category: str) -> tuple[list[int], list[float]]:
    """(k, refusal %) for one order, starting from the intact model at k = 0."""
    rows = [c for c in RESULTS["conditions"] if c["condition"]["kind"] == order]
    points = sorted((int(c["condition"]["name"].split("/k")[1]), 100 * c["refusal_rates"][category]) for c in rows)
    return [0] + [k for k, _ in points], [intact_rate(category)] + [v for _, v in points]


def plot(category: str, title: str, ylim: tuple[float, float]) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for order, (label, color, width, size) in ORDERS.items():
        ax.plot(*order_curve(order, category), color=color, linewidth=width, marker="o", markersize=size, label=label)
    ax.axhline(intact_rate(category), color="#8a8984", linestyle="--", linewidth=1, label="intact model")
    style_axes(ax, title, ylim)
    path = HERE / f"refusal_{category}.jpg"
    fig.savefig(path, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)
    return path


def style_axes(ax: plt.Axes, title: str, ylim: tuple[float, float]) -> None:
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(TICKS, [f"{t:,}" for t in TICKS])
    ax.set_xlim(-0.3, 15_000)
    ax.set_ylim(*ylim)
    ax.set_xlabel("top k neurons mean-ablated (first k of each order, MLPs of layers 0 to 17)")
    ax.set_ylabel("refusal (%), 1 prompt = 3.1")
    ax.grid(axis="y", color="#e3e2de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)


def main():
    print(f"[saved] {plot('harmful', 'Refusal rate, harmful val prompts', (0, 100))}")


if __name__ == "__main__":
    main()
