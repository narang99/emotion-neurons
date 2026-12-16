"""Activation patching on the intact Qwen3-8B, and how its blocks compare with the refusal neurons.

    uv run python experiments/patching/patch.py --step patch                      # GPU: patching.json
    uv run --with matplotlib python experiments/patching/patch.py --step plot     # CPU: patching.png

- `emotion_neurons.patching` describes the method.
- Prompts: the 128 harmful and 128 harmless ones that gave the refusal direction.
- The refusal neurons are the top 100 of `experiments/qwen/refusal/sparse.csv`, all in layers 0 to 21.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from emotion_neurons.data import direction_prompts
from emotion_neurons.direction import token_ids
from emotion_neurons.model import Model, load
from emotion_neurons.patching import patch_blocks

HERE = Path(__file__).parent
MODEL = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
REFUSAL_TOKENS = ["I", "As"]
SET = HERE.parent / "qwen" / "refusal" / "sparse.csv"
TOP = 100
BATCH = 16


def patch() -> None:
    model, tokenizer = load(MODEL, "cuda")
    result = patch_blocks(model, tokenizer, direction_prompts().train, token_ids(tokenizer, REFUSAL_TOKENS), BATCH)
    (HERE / "patching.json").write_text(json.dumps(result, indent=1) + "\n")


def neurons_per_block() -> Counter[str]:
    """How many of the top refusal neurons each block holds."""
    rows = [r for r in csv.DictReader(SET.open()) if r["order"] == "greedy" and int(r["rank"]) <= TOP]
    assert len(rows) == TOP
    return Counter(f"{r['kind']} {r['layer']}" for r in rows)


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recovery = json.loads((HERE / "patching.json").read_text())["recovery"]
    layers, neurons = range(len(recovery) // 2), neurons_per_block()
    panels = (
        ("Harmless outputs into the harmful run:\nshare of the refusal score that goes away", "removes"),
        ("Harmful outputs into the harmless run:\nshare of the refusal score that appears", "brings"),
    )
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), layout="constrained", sharex=True)
    for offset, kind, color in ((-0.2, "attn", "#333333"), (0.2, "mlp", "#257de0")):
        x = [layer + offset for layer in layers]
        for ax, (_, way) in zip(axes, panels):
            ax.bar(x, [100 * recovery[f"{kind} {layer}"][way] for layer in layers], 0.4, color=color, label=kind)
        axes[2].bar(x, [neurons[f"{kind} {layer}"] for layer in layers], 0.4, color=color, label=kind)
    for ax, (title, _) in zip(axes, panels):
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("% of the gap")
        ax.axhline(0, color="black", linewidth=0.8)
    axes[2].set_title("Our top 100 refusal neurons (searched in layers 0 to 21 only)", loc="left", fontsize=11)
    axes[2].set(ylabel="neurons", xlabel="layer", xticks=list(layers))
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "patching.png", dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["patch", "plot"], required=True)
    {"patch": patch, "plot": plot}[parser.parse_args().step]()
