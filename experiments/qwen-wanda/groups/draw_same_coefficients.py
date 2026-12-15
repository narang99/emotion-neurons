"""Each group's summed write at 50% pruning, with the original or the pruned coefficients: `fig_D_same_coefficients.png`.

uv run --with matplotlib python experiments/qwen-wanda/groups/draw_same_coefficients.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
BLUE, BLACK, RED = "#257de0", "#333333", "#d6336c"


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))


def main() -> None:
    vectors = np.load(HERE / "vectors.npz")
    neurons = json.loads((HERE / "numbers.json").read_text())["neurons"]
    intact, pruned = vectors["columns_intact"].astype(float), vectors["columns_50"].astype(float)
    before, after = (np.array([n[k] for n in neurons]) for k in ("coef_intact", "coef_50"))
    group = np.array([n["group"] for n in neurons])
    members = {
        "common 7": group == "common",
        "replaced 3": group == "replaced",
        "new 3": group == "new",
        "intact top 10": group != "new",
    }
    rows = (
        ("pruned vectors, ORIGINAL coefficients\n(no rebalancing)", before, pruned, BLUE),
        ("pruned vectors, PRUNED coefficients\n(what really happens)", after, pruned, BLACK),
        ("original vectors, PRUNED coefficients\n(only rebalancing)", after, intact, RED),
    )
    fig, axes = plt.subplots(3, 4, figsize=(15, 11.6), layout="constrained")
    for column, (name, m) in enumerate(members.items()):
        x = before[m] @ intact[m]
        sums = [coefs[m] @ columns[m] for _, coefs, columns, _ in rows]
        limit = 1.05 * max(abs(v).max() for v in (x, *sums))
        for ax, y, (label, _, _, color) in zip(axes[:, column], sums, rows, strict=True):
            ax.scatter(x, y, s=5, alpha=0.4, linewidths=0, color=color)
            ax.plot([-limit, limit], [-limit, limit], "k--", linewidth=1)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
            lengths = f"length {np.linalg.norm(x):.1f} to {np.linalg.norm(y):.1f}"
            ax.set_title(f"cosine {cosine(x, y):.3f}, {lengths}", fontsize=10.5)
            if column == 0:
                ax.set_ylabel(label)
        axes[0, column].set_title(f"{name}\n{axes[0, column].get_title()}", fontsize=10.5)
        axes[2, column].set_xlabel("value in the intact model")
    fig.suptitle("Each group's summed write at 50% pruning. Each point is one of 4096 numbers (dashed: unchanged)")
    fig.savefig(HERE / "fig_D_same_coefficients.png", dpi=120)


if __name__ == "__main__":
    main()
