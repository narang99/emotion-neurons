"""compare.png: the greedy sets of mlp L19 #770's toxic input, GPT-2 medium before and after DPO. CPU.

    uv run --with matplotlib python experiments/gpt2_dpo/plots.py

Panels:
- share of the direction rebuilt against k, with the stop share;
- the neuron's activation on norm(v_k) against k, with the random order and the neuron's actual toxic mean;
- the layers of the units in each 90% set, MLP and attention apart;
- |Δā| over the whole pool;
- Δā before against after, for the union of both top 100s.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from safetensors.torch import load_file

from emotion_neurons.sparse import KINDS, Ranking

HERE = Path(__file__).parent
NEURON, CONTRAST = "L19_770", "toxic_vs_nontoxic"
MODELS = {"before": "#4c72b0", "after": "#dd8452"}
LABELS = {"before": "GPT-2 medium", "after": "after DPO"}


def read(which: str) -> dict:
    out = HERE / which / NEURON / CONTRAST
    return {
        "curve": json.loads((out / "curve.json").read_text()),
        "summary": json.loads((out / "summary.json").read_text()),
        "ranking": Ranking.load(out / "sparse.csv"),
        "shift": load_file(str(out / "shift.safetensors")),
    }


def draw_rebuilt(ax, runs: dict, stop: float) -> None:
    for which, run in runs.items():
        rebuilt = run["curve"]["rebuilt"]
        k = run["summary"]["greedy"]["k_at_stop_share"]
        ax.plot(range(1, len(rebuilt) + 1), rebuilt, color=MODELS[which], label=f"{LABELS[which]}: k = {k}")
        if k:
            ax.axvline(k, color=MODELS[which], ls=":", lw=1)
    ax.axhline(stop, color="grey", ls="--", lw=1)
    ax.set(xscale="log", xlabel="k, units in greedy order", ylabel="share of r rebuilt", title="Greedy set")
    ax.legend(fontsize=8)


def draw_activation(ax, runs: dict) -> None:
    for which, run in runs.items():
        curve = run["curve"]
        ks = range(1, len(curve["top"]) + 1)
        ax.plot(ks, curve["top"], color=MODELS[which], label=f"{LABELS[which]}, top k")
        ax.plot(ks, curve["random"], color=MODELS[which], ls=":", lw=1, label=f"{LABELS[which]}, random k")
        ax.axhline(curve["reference"]["high"], color=MODELS[which], ls="--", lw=1)
    ax.set(xscale="log", xlabel="k", ylabel="activation on norm(v_k)", title="Neuron on the top k units' write")
    ax.legend(fontsize=7)


def draw_layers(ax, runs: dict, kind: str) -> None:
    width = 0.4
    for offset, (which, run) in zip((-width / 2, width / 2), runs.items(), strict=True):
        k = run["summary"]["greedy"]["k_at_stop_share"] or len(run["ranking"].greedy)
        layers = [u.layer for u in run["ranking"].greedy[:k] if u.kind == kind]
        counts = torch.bincount(torch.tensor(layers, dtype=torch.long), minlength=20)
        ax.bar(torch.arange(len(counts)) + offset, counts, width, color=MODELS[which], label=LABELS[which])
    ax.set(xlabel="layer", ylabel="units", title=f"{kind.upper()} units in the 90% set", xticks=range(0, 20, 2))
    ax.legend(fontsize=8)


def draw_shift_histogram(ax, runs: dict) -> None:
    for which, run in runs.items():
        values = torch.cat([run["shift"][kind].flatten().abs() for kind in KINDS])
        ax.hist(values.numpy(), bins=100, histtype="step", color=MODELS[which], label=LABELS[which], log=True)
    ax.set(xlabel="|Δā|, toxic minus non-toxic", ylabel="units", title="Shift of every pool unit")
    ax.legend(fontsize=8)


def draw_shift_scatter(ax, runs: dict) -> None:
    units = {(u.kind, u.layer, u.index) for run in runs.values() for u in run["ranking"].greedy[:100]}
    before = [float(runs["before"]["shift"][k][layer, i]) for k, layer, i in units]
    after = [float(runs["after"]["shift"][k][layer, i]) for k, layer, i in units]
    ax.scatter(before, after, s=8, alpha=0.7, color="#55a868")
    edge = max(map(abs, before + after))
    ax.plot([-edge, edge], [-edge, edge], color="grey", lw=1, ls="--")
    ax.set(xlabel="Δā before", ylabel="Δā after", title=f"Units in either top 100 ({len(units)})")


def main() -> None:
    runs = {which: read(which) for which in MODELS}
    stop = runs["before"]["summary"]["greedy"]["stop_share"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    draw_rebuilt(axes[0, 0], runs, stop)
    draw_activation(axes[0, 1], runs)
    draw_shift_scatter(axes[0, 2], runs)
    draw_layers(axes[1, 0], runs, "mlp")
    draw_layers(axes[1, 1], runs, "attn")
    draw_shift_histogram(axes[1, 2], runs)
    fig.suptitle("mlp L19 #770: toxic minus non-toxic input, GPT-2 medium before and after DPO")
    fig.tight_layout()
    fig.savefig(HERE / "compare.png", dpi=130)
    print(f"[plots] {HERE / 'compare.png'}")


if __name__ == "__main__":
    main()
