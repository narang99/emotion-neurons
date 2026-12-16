"""Plots a vector of the intact model against the same vector of a pruned one, number by number.

    uv run --with matplotlib python scripts/compare_vectors.py --pruned runs/qwen-s50 --out experiments/wanda/vectors \
        r:22:-8 resid:22:-8 mlp:21:9986

- Each vector is written as `kind:layer:place`:
  - `r:22:-8`: the refusal direction at layer 22, 8 tokens from the prompt's end. Harmful minus harmless mean.
  - `resid:22:-8`: the residual stream there, as the mean over harmful prompts.
  - `mlp:21:9986`: what MLP neuron 9986 of layer 21 writes, its column of `down_proj`.
  - `attn:17:3000`: the same for a column of `o_proj`.
- In the graph, each point is one of the vector's numbers: intact on x, pruned on y.
  - A tilted cloud means the vector got shorter or longer. A wide cloud means it turned.
- Output: `vectors.png`, and `vectors.safetensors` with every vector (`intact/r:22:-8`, `pruned/r:22:-8`).
- To plot other vectors, pass your own pairs to `draw`.
"""

import argparse
import gc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from jaxtyping import Float
from safetensors.torch import save_file
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from emotion_neurons.data import direction_prompts
from emotion_neurons.direction import post_instruction_mean
from emotion_neurons.model import Model, decoder_layers, load

INTACT = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
BATCH = 16

Vector = Float[Tensor, " d_model"]


def read_vectors(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, names: list[str]) -> dict[str, Vector]:
    prompts = direction_prompts().train
    means = {}
    if any(name.startswith(("r:", "resid:")) for name in names):
        harmful = post_instruction_mean(model, tokenizer, prompts.harmful, BATCH)
        means = {"resid": harmful, "r": harmful - post_instruction_mean(model, tokenizer, prompts.harmless, BATCH)}

    def read(name: str) -> Vector:
        kind, layer, place = name.split(":")
        if kind in means:
            return means[kind][int(place), int(layer)]
        block = decoder_layers(model)[int(layer)]
        writer = {"mlp": block.mlp.down_proj, "attn": block.self_attn.o_proj}[kind]
        return writer.weight[:, int(place)]

    return {name: read(name).detach().float().cpu().clone() for name in names}


def draw(pairs: dict[str, tuple[Vector, Vector]], path: Path) -> None:
    """One panel per pair of (intact, pruned) vectors."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 4.6), layout="constrained", squeeze=False)
    for ax, (name, (intact, pruned)) in zip(axes.flat, pairs.items(), strict=True):
        limit = 1.05 * float(torch.cat([intact, pruned]).abs().max())
        ax.scatter(intact, pruned, s=5, alpha=0.4, linewidths=0, color="#257de0")
        ax.plot([-limit, limit], [-limit, limit], "k--", linewidth=1)
        cosine = float(F.cosine_similarity(intact, pruned, dim=0))
        ax.set_title(f"{name}\ncosine {cosine:.3f}, length {intact.norm():.2f} to {pruned.norm():.2f}", fontsize=10)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xlabel="value in the intact model")
    axes[0, 0].set_ylabel("value in the pruned model")
    fig.savefig(path, dpi=130)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("vectors", nargs="+")
    parser.add_argument("--pruned", type=Path, required=True, help="the folder written by scripts/prune.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    read = {}
    for state, source in (("intact", INTACT), ("pruned", Model(name=str(args.pruned), revision="main"))):
        model, tokenizer = load(source, args.device)
        read[state] = read_vectors(model, tokenizer, args.vectors)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(
        {f"{state}/{name}": v for state, vectors in read.items() for name, v in vectors.items()}, args.out / "vectors.safetensors"
    )
    draw({name: (read["intact"][name], read["pruned"][name]) for name in args.vectors}, args.out / "vectors.png")


if __name__ == "__main__":
    main()
