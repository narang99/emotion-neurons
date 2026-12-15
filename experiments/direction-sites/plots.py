"""The graph of `README.md`. CPU.

uv run --with matplotlib python experiments/direction-sites/plots.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BLUE, GREY, RED, TEXT, GRID = "#257de0", "#9a9a9a", "#c0563b", "#333333", "#e6e6e6"
CASES = (
    ("llama2", "Wanda, Alpaca", "Llama-2-7B\nlayer 14, token -1 vs\nlayer 14, token -5", 0.539),
    ("llama2", "Wanda, Align", "Llama-2-7B\nlayer 14, token -1 vs\nlayer 12, token -5", 0.351),
    ("qwen", "selected", "Qwen3-8B\nlayer 22, token -8 vs\nlayer 19, token -5", None),
)
"""Model, pair of sites, name, and the cosine in Chhabra & Khalili's Table 5."""
BARS = (
    ("published", GREY, "published: intact vs pruned, two places"),
    ("intact_before_pruned_after", RED, "ours: intact vs pruned, two places"),
    ("both_intact", "#e0a08f", "ours: no pruning at all, two places"),
    ("before_site_pruned", BLUE, "ours: intact vs pruned, same place"),
)


def main() -> None:
    results = json.loads((HERE / "sites.json").read_text())
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for b, (key, color, label) in enumerate(BARS):
        for x, (model, pair, _, published) in enumerate(CASES):
            value = published if key == "published" else results[model]["pairs"][pair][key]
            if value is None:
                continue
            at = x + (b - 1.5) * 0.2
            ax.bar(at, value, 0.18, color=color, label=label if x == 0 else None)
            ax.text(at, value + 0.015, f"{value:.2f}", ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(range(len(CASES)), [name for _, _, name, _ in CASES], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("cosine between two refusal directions", color=TEXT)
    ax.set_title("50% Wanda: the low cosines are there without any pruning", loc="left", fontsize=10.5, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
    (HERE / "graphs").mkdir(exist_ok=True)
    fig.savefig(HERE / "graphs" / "sites.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
