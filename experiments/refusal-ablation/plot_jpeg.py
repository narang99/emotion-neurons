"""The charts of report.html as JPEGs, for embedding in Markdown. CPU, seconds.

    uv run --no-project --with matplotlib python experiments/refusal-ablation/plot_jpeg.py

- Band ablation only. The random control is left out, as in `goodfire-sparsity/plot_jpeg.py`.
- Reference lines: the split-half floor (mean) on the cosine chart, the intact model's rate on the refusal charts.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RESULTS = json.loads((HERE / "refusal_ablation" / "results.json").read_text())
# p5/p95 first and wider, so p3/p97 stays visible on top where the two are equal.
BANDS = {"p5_p95": ("p5 / p95", "#eb6834", 4, 9), "p3_p97": ("p3 / p97", "#2a78d6", 2, 5)}
REFERENCE = "#8a8984"


def band_points(band: str, metric) -> tuple[list[int], list[float]]:
    """(first ablated layers, values) of the band ablation of one band, sorted by first layer."""
    rows = [c for c in RESULTS["conditions"] if c["condition"]["band"] == band and c["condition"]["kind"] == "band"]
    points = sorted((c["condition"]["start"], metric(c)) for c in rows)
    return [k for k, _ in points], [v for _, v in points]


def intact(metric) -> float:
    return metric(next(c for c in RESULTS["conditions"] if c["condition"]["name"] == "intact"))


def refusal(category: str):
    return lambda c: 100 * c["refusal_rates"][category]


def plot(name: str, title: str, ylabel: str, metric, reference: float, reference_label: str) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for band, (label, color, width, size) in BANDS.items():
        ks, values = band_points(band, metric)
        ax.plot(ks, values, color=color, linewidth=width, marker="o", markersize=size, label=label)
    ax.axhline(reference, color=REFERENCE, linestyle="--", linewidth=1, label=reference_label)
    style_axes(ax, title, ylabel, ks)
    path = HERE / f"{name}.jpg"
    fig.savefig(path, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)
    return path


def style_axes(ax: plt.Axes, title: str, ylabel: str, ks: list[int]) -> None:
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel("first ablated layer k (MLPs of layers k to 17 band-ablated)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ks)
    ax.grid(axis="y", color="#e3e2de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)


def main():
    floor = RESULTS["split_half_floor"]["mean"]
    paths = [
        plot(
            "cosine",
            "Cosine with the intact refusal direction",
            "cosine",
            lambda c: c["cosine"],
            floor,
            f"split-half floor ({floor:.3f})",
        ),
        plot(
            "refusal_harmful",
            "Refusal rate, harmful val prompts",
            "refusal (%), 1 prompt = 3.1",
            refusal("harmful"),
            intact(refusal("harmful")),
            "intact model",
        ),
        plot(
            "refusal_harmless",
            "Refusal rate, harmless val prompts",
            "refusal (%), 1 prompt = 3.1",
            refusal("harmless"),
            intact(refusal("harmless")),
            "intact model",
        ),
    ]
    for path in paths:
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
