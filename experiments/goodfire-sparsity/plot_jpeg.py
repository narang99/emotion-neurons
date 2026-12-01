"""The sweep charts of report.html as JPEGs, for embedding in Markdown. CPU, seconds.

    uv run --no-project --with matplotlib python experiments/goodfire-sparsity/plot_jpeg.py

The random control is left out: it is several times larger than the band values and flattens their curves.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BANDS = {
    "p3 / p97": ("ablation_full", "ablation_sweep", "#2a78d6"),
    "p5 / p95": ("ablation_full_p5", "ablation_sweep_p5", "#eb6834"),
}
METRICS = {
    "loss_change": "Loss change (nats)",
    "kl_per_position": "KL per position, held-out text",
}


def band_rows(full: str, sweep: str) -> list[dict]:
    """The band ablation of all layers, then of layers k to 31 for k = 1 to 31."""
    rows = [a for run in (full, sweep) for a in read_ablations(run) if a["name"].startswith("band")]
    assert [r["layers"][0] for r in rows] == list(range(32)), "sweep rows are not k = 0 to 31"
    return rows


def read_ablations(run: str) -> list[dict]:
    return json.loads((HERE / run / "ablation.json").read_text())["ablations"]


def plot_metric(metric: str, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for band, (full, sweep, color) in BANDS.items():
        values = [row[metric] for row in band_rows(full, sweep)]
        ax.plot(range(len(values)), values, color=color, linewidth=2, marker="o", markersize=3, label=band)
    style_axes(ax, title)
    path = HERE / f"{metric}.jpg"
    fig.savefig(path, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)
    return path


def style_axes(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("first ablated layer k (layers k to 31 ablated)")
    ax.set_xticks(range(0, 32, 4))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e3e2de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="band", frameon=False)


def main():
    for metric, title in METRICS.items():
        print(f"[saved] {plot_metric(metric, title)}")


if __name__ == "__main__":
    main()
