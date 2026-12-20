"""Qwen3-8B: which units drive a top refusal neuron. GPU.

    uv run python experiments/qwen/neuron_input.py            # the neuron at rank 1 of refusal/sparse.csv
    uv run python experiments/qwen/neuron_input.py --rank 2   # another neuron

Writes `neuron_input/L<layer>_<index>/harmful_vs_harmless/`: `curve.json`, `sparse.csv`, `direction.safetensors`.
"""

import argparse
import gc
import json

import torch
from refusal import HERE, MODEL
from safetensors.torch import save_file

from emotion_neurons.data import direction_prompts
from emotion_neurons.model import load, prompt_rows
from emotion_neurons.neuron_input import GroupMeans, NeuronSite, Weights, prompt_means, trace
from emotion_neurons.sparse import Ranking

REFUSAL = HERE / "refusal"
OUT = HERE / "neuron_input"
GREEDY_STEPS = 1000
PROMPT_BATCH = 16


def refusal_neuron(rank: int) -> NeuronSite:
    """The MLP neuron at `rank` of r's greedy order, read at r's token."""
    unit = Ranking.load(REFUSAL / "sparse.csv").greedy[rank - 1]
    assert unit.kind == "mlp", f"rank {rank} is {unit.name}, not an MLP neuron"
    from_end = json.loads((REFUSAL / "direction.json").read_text())["choice"]["from_end"]
    return NeuronSite(layer=unit.layer, index=unit.index, from_end=from_end)


def harmful_and_harmless(model, tokenizer, site: NeuronSite) -> tuple[GroupMeans, GroupMeans]:
    """The prompts r was computed from, at r's token."""
    train = direction_prompts().train

    def means(name: str, prompts: list[str]) -> GroupMeans:
        return prompt_means(model, name, prompt_rows(tokenizer, prompts), tokenizer.pad_token_id, site, PROMPT_BATCH)

    return means("harmful", train.harmful), means("harmless", train.harmless)


def trace_and_save(weights: Weights, high: GroupMeans, low: GroupMeans, site: NeuronSite, device: str) -> None:
    curve, ranking, target = trace(weights, high, low, site, steps=GREEDY_STEPS, seed=0, device=device)
    folder = OUT / site.name / f"{high.name}_vs_{low.name}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "curve.json").write_text(curve.model_dump_json() + "\n")
    ranking.save(folder / "sparse.csv")
    save_file({"direction": target.float().contiguous()}, str(folder / "direction.safetensors"))
    print(f"[{folder.name}] n {curve.n}, actual {curve.actual}, on the target {curve.on_target:.2f}", flush=True)
    print(f"[{folder.name}] top 10 {[unit.name for unit in ranking.greedy[:10]]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    site = refusal_neuron(args.rank)
    model, tokenizer = load(MODEL, args.device)
    high, low = harmful_and_harmless(model, tokenizer, site)
    weights = Weights.of(model, site)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    trace_and_save(weights, high, low, site, args.device)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
