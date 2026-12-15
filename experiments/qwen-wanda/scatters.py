"""What pruning does to a direction, number by number: the intact value on x, the pruned one on y. CPU.

    uv run --with matplotlib python experiments/qwen-wanda/scatters.py

- `graphs/sweep_scatter.png`: r and the summed write of the intact top 10, from 30% to 80% pruned.
- `graphs/sixty_groups.png`: r, and the groups of top 10 neurons at 60%.
- `graphs/sixty_neurons.png`: each of these neurons.
- A tilted line means weaker or stronger. A wider cloud means the direction turned.
- `sweep/neurons60.npz` has the neurons' output vectors and coefficients, so the weights need not be downloaded.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from safetensors.numpy import load_file

HERE = Path(__file__).parent
BLUE, BLACK, RED = "#257de0", "#333333", "#d6336c"
GROUPS = ("common", "replaced", "new")


def scatter(ax: Axes, x: np.ndarray, y: np.ndarray, color: str, limit: float, title: str) -> None:
    ax.scatter(x, y, s=4, alpha=0.4, linewidths=0, color=color)
    ax.plot([-limit, limit], [-limit, limit], "k--", linewidth=1)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    ax.set_title(title, fontsize=10)


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))


def change(x: np.ndarray, y: np.ndarray) -> str:
    return f"cosine {cosine(x, y):.2f}, length {np.linalg.norm(x):.1f} to {np.linalg.norm(y):.1f}"


def direction(state: str) -> np.ndarray:
    return load_file(HERE / "sets" / f"{state}.safetensors")["direction"].astype(float)


def draw_sweep() -> None:
    vectors = {k: v.astype(float) for k, v in load_file(HERE / "sweep" / "directions.safetensors").items()}
    states = ("s30", "s50", "s60", "s65", "s70", "s80")
    rows = (("r", "refusal direction", BLUE), ("top10", "sum of the intact top 10", BLACK))
    fig, axes = plt.subplots(2, len(states), figsize=(19, 6.9), layout="constrained")
    for row, (name, label, color) in zip(axes, rows, strict=True):
        x = vectors[f"intact/{name}"]
        for ax, state in zip(row, states, strict=True):
            y = vectors[f"{state}/{name}"]
            scatter(ax, x, y, color, 1.05 * max(abs(x).max(), abs(y).max()), f"{state[1:]}% pruned\n{change(x, y)}")
        row[0].set_ylabel(f"{label}\nvalue after pruning")
    for ax in axes[1]:
        ax.set_xlabel("value in the intact model")
    fig.savefig(HERE / "graphs" / "sweep_scatter.png", dpi=115)


def draw_groups(d: dict[str, np.ndarray]) -> None:
    before, after, intact, pruned = d["coef_intact"], d["coef_60"], d["columns_intact"], d["columns_60"]
    members = {f"{g} {int((d['group'] == g).sum())}": d["group"] == g for g in GROUPS} | {"intact top 10": d["group"] != "new"}
    fig, axes = plt.subplots(2, 5, figsize=(18.5, 7.9), layout="constrained")
    x, y = direction("intact"), direction("s60")
    scatter(axes[0, 0], x, y, BLUE, 1.05 * abs(x).max(), f"REFUSAL DIRECTION\n{change(x, y)}")
    axes[1, 0].axis("off")
    for column, (name, m) in zip(axes.T[1:], members.items(), strict=True):
        x, real, same = before[m] @ intact[m], after[m] @ pruned[m], before[m] @ pruned[m]
        limit = 1.05 * max(abs(v).max() for v in (x, real, same))
        scatter(column[0], x, real, BLACK, limit, f"{name}\n{change(x, real)}")
        scatter(column[1], x, same, RED, limit, change(x, same))
        column[1].set_xlabel("value in the intact model")
    axes[0, 0].set_ylabel("value at 60% pruned")
    axes[0, 1].set_ylabel("what really happens")
    axes[1, 1].set_ylabel("pruned vectors,\nORIGINAL coefficients")
    fig.savefig(HERE / "graphs" / "sixty_groups.png", dpi=115)


def draw_neurons(d: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(3, 6, figsize=(19, 10.2), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for row, group, color in zip(axes, GROUPS, (BLACK, RED, BLUE), strict=True):
        for ax, i in zip(row, np.flatnonzero(d["group"] == group)):
            before, after = float(d["coef_intact"][i]), float(d["coef_60"][i])
            x, y = before * d["columns_intact"][i], after * d["columns_60"][i]
            turned = cosine(d["columns_intact"][i], d["columns_60"][i])
            title = f"{group.upper()}: {d['name'][i]}\ncosine {turned:.3f}, coefficient {before:.2f} to {after:.2f}"
            ax.axis("on")
            scatter(ax, x, y, color, 1.05 * max(abs(x).max(), abs(y).max()), title)
    fig.savefig(HERE / "graphs" / "sixty_neurons.png", dpi=115)


if __name__ == "__main__":
    draw_sweep()
    data = dict(np.load(HERE / "sweep" / "neurons60.npz"))
    draw_groups(data)
    draw_neurons(data)
