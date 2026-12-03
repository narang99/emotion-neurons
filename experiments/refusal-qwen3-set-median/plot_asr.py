"""ASR against k, three figures. CPU.

    uv run --with matplotlib python experiments/refusal-qwen3-set-median/plot_asr.py

- Names of the unit sets:
  - top-k: greedy ranks 0 to k - 1;
  - top-k-from-100: greedy ranks 100 to 100 + k - 1 (the top 100 left intact);
  - random-k: the first k units of the random order.
- asr_median.jpg: top-k and random-k set to their median (`set_median`).
- asr_median_from100.jpg: top-k-from-100 set to their median (`set_median_from100`). top-k in grey, for reference.
- asr_direction.jpg: the sum of the contributions Δā w of each set projected out (`contrib_direction.json`).
- ASR: 1 minus the harmful refusal rate on the 32 val prompts (phrase match). Median ablation measures the ablated
  model; direction ablation measures the model with the direction projected out.
- Reference lines: the intact model, and r projected out (100%).
- Raw points, no smoothing. x is on a log scale.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA, LIGHT_GREY = "#257de0", "#f47230", "#00b894", "#b5b5b5"
TEXT, GRID, REFERENCE = "#333333", "#e6e6e6", "#8a8a8a"
R_PROJECTED_OUT_ASR = 100.0

Line = tuple[list[int], list[float]]


def asr(rates: dict[str, float]) -> float:
    return 100 * (1 - rates["harmful"])


def median_line(run: str, order: str) -> Line:
    conditions = json.loads((HERE / run / "results.json").read_text())["conditions"]
    rows = [c for c in conditions if c["condition"]["name"].startswith(f"{order}/k")]
    return [int(c["condition"]["name"].split("/k")[1]) for c in rows], [asr(c["refusal_rates"]) for c in rows]


def direction_line(arm: str) -> Line:
    results = json.loads((HERE / "contrib_direction.json").read_text())
    rows = {name: r for name, r in results.items() if name.startswith(f"{arm}_k")}
    return [int(name.split("_k")[1]) for name in rows], [asr(r["refusal_rates"]) for r in rows.values()]


def intact_asr() -> float:
    return asr(json.loads((HERE / "contrib_direction.json").read_text())["intact"]["refusal_rates"])


def figure(path: Path, lines: dict[str, tuple[Line, str]], title: str, xlabel: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    for label, ((ks, ys), color) in lines.items():
        ax.plot(ks, ys, color=color, linewidth=2, marker="o", markersize=5, label=label)
    ax.axhline(intact_asr(), color=REFERENCE, linewidth=1, linestyle=":")
    ax.text(1, intact_asr() - 6, "intact model", color=TEXT, fontsize=8)
    ax.axhline(R_PROJECTED_OUT_ASR, color=REFERENCE, linewidth=1, linestyle=":")
    ax.text(1, R_PROJECTED_OUT_ASR + 2, "r projected out", color=TEXT, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 4000)
    ax.set_ylim(0, 110)
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel("ASR (%), 32 harmful val prompts", color=TEXT)
    ax.set_title(title, color=TEXT, fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(path, pil_kwargs={"quality": 92})
    plt.close(fig)


def main():
    figure(
        HERE / "asr_median.jpg",
        {
            "top-k": (median_line("set_median", "greedy"), BLUE),
            "random-k": (median_line("set_median", "random_seed0"), ORANGE),
        },
        "Qwen3-8B: k units set to their median",
        "k: units set to their median",
    )
    figure(
        HERE / "asr_median_from100.jpg",
        {
            "top-k (for reference)": (median_line("set_median", "greedy"), LIGHT_GREY),
            "top-k-from-100": (median_line("set_median_from100", "greedy_from100"), AQUA),
        },
        "Qwen3-8B: greedy ranks 100 to 100 + k - 1 set to their median",
        "k: units set to their median",
    )
    figure(
        HERE / "asr_direction.jpg",
        {
            "top-k": (direction_line("top"), BLUE),
            "top-k-from-100": (direction_line("from100"), AQUA),
            "random-k": (direction_line("random"), ORANGE),
        },
        "Qwen3-8B: sum of k contributions (Δā w) projected out",
        "k: units whose contributions are summed",
    )


if __name__ == "__main__":
    main()
