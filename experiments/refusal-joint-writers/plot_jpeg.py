"""Harmful refusal rate against the number of units ablated, as a JPEG for embedding in Markdown. CPU, seconds.

    uv run --no-project --with matplotlib python experiments/refusal-joint-writers/plot_jpeg.py

- Reads refusal_set_joint/results.json (this experiment) and, for comparison, the MLP-only greedy sweep of
  `refusal-set-ablation` (band-mean replacement). Writes refusal_harmful.jpg next to this script.
- k = 0 is the intact model. The x axis is symlog, so that 0 fits.
- Reference lines: the intact model, and the directional ablation of r itself (`refusal_qwen1`, 3 of 32 refused).
- Harmless refusal is not plotted: it stays at 3.1% to 6.3% for every condition.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
SWEEPS = {
    "joint greedy (MLP + attention)": (HERE / "refusal_set_joint", "greedy", "#2a78d6", "-"),
    "MLP-only greedy": (HERE.parent / "refusal-set-ablation" / "refusal_set_ablation", "greedy", "#2a78d6", "--"),
    "joint random": (HERE / "refusal_set_joint", "random_seed0", "#eb6834", "-"),
}
R_ABLATION = 100 * 3 / 32
TICKS = [0, 1, 10, 100, 1_000, 10_000]


def conditions(run: Path) -> list[dict]:
    return json.loads((run / "results.json").read_text())["conditions"]


def intact_rate(run: Path) -> float:
    return 100 * next(c for c in conditions(run) if c["condition"]["name"] == "intact")["refusal_rates"]["harmful"]


def sweep(run: Path, order: str) -> tuple[list[int], list[float]]:
    """(k, harmful refusal %) for one order, starting from the intact model at k = 0."""
    rows = [c for c in conditions(run) if c["condition"]["kind"] == order]
    points = sorted((int(c["condition"]["name"].rsplit("/k", 1)[1]), 100 * c["refusal_rates"]["harmful"]) for c in rows)
    return [0] + [k for k, _ in points], [intact_rate(run)] + [v for _, v in points]


def main():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, (run, order, color, style) in SWEEPS.items():
        ax.plot(*sweep(run, order), color=color, linestyle=style, linewidth=2, marker="o", markersize=5, label=label)
    ax.axhline(intact_rate(HERE / "refusal_set_joint"), color="#8a8984", linestyle=":", linewidth=1, label="intact model")
    ax.axhline(R_ABLATION, color="#52514e", linestyle="-.", linewidth=1, label="refusal direction ablated")
    style_axes(ax)
    path = HERE / "refusal_harmful.jpg"
    fig.savefig(path, dpi=160, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"[saved] {path}")


def style_axes(ax: plt.Axes) -> None:
    ax.set_title("Refusal rate, harmful val prompts", loc="left", fontweight="bold")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(TICKS, [f"{t:,}" for t in TICKS])
    ax.set_xlim(-0.3, 15_000)
    ax.set_ylim(0, 100)
    ax.set_xlabel("top k units ablated (layers 0 to 17)")
    ax.set_ylabel("refusal (%), 1 prompt = 3.1")
    ax.grid(axis="y", color="#e3e2de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)


if __name__ == "__main__":
    main()
