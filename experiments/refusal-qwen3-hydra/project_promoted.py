"""Project the reranked top-ten writers' summed contribution out of intact Qwen3-8B."""

import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig
from emotion_neurons.datasets import example_set, input_ids_per_category, render_split
from emotion_neurons.datasets.base import Example
from emotion_neurons.directions import ablation_hooks, hooked, is_refusal
from emotion_neurons.models import adapter_for, writer_projection
from emotion_neurons.pool import writer_of
from emotion_neurons.refusal_ablation import cosine, refusal_replies

HERE = Path(__file__).parent
ATLAS = HERE.parent / "refusal-qwen3-atlas"
RUNS = Path("runs/refusal-qwen3-hydra")


def summed_directions(model, adapter, writers):
    weights = torch.stack(
        [
            writer_projection(adapter, model, writer_of(w["writer"]), w["layer"]).weight[:, w["neuron"]].double().cpu()
            for w in writers
        ],
        dim=1,
    )
    return {
        source: weights @ torch.tensor([w["means"][source][0] - w["means"][source][1] for w in writers], dtype=torch.float64)
        for source in ("mean_clamp", "intact")
    }


@torch.no_grad()
def main():
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
    writers = json.loads((HERE / "writers.json").read_text())[:10]
    assert [w["ranks"]["mean_clamp"] for w in writers] == list(range(1, 11))
    r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
    r_prime = load_file(str(RUNS / "directions.safetensors"))["mean_clamp"]
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    prompts = example_set(cfg.data)
    cached_val = RUNS / "val_prompts.json"
    if cached_val.exists():
        examples = [Example.model_validate(row) for row in json.loads(cached_val.read_text())]
        val = {
            category: [
                prompts.render(example, tokenizer, adapter).input_ids for example in examples if example.category == category
            ]
            for category in ("harmful", "harmless")
        }
    else:
        val = input_ids_per_category(render_split(prompts, "val", tokenizer, adapter))
    assert all(len(rows) == cfg.data.n_val for rows in val.values())
    g = RefusalCheckConfig()
    result = {
        "background": "intact",
        "writers": [{key: w[key] for key in ("writer", "layer", "neuron", "ranks")} for w in writers],
        "arms": {},
    }
    all_replies = {}
    for source, summed in summed_directions(model, adapter, writers).items():
        unit = (summed / summed.norm()).to(model.device, model.dtype)
        with hooked(ablation_hooks(model, unit)):
            replies = refusal_replies(model, tokenizer, val, g)
        matches = {
            category: [i for i, reply in enumerate(rows) if is_refusal(reply, g.refusal_phrases)]
            for category, rows in replies.items()
        }
        all_replies[source] = replies
        result["arms"][source] = {
            "norm": float(summed.norm()),
            "cosine_with_r": cosine(summed, r),
            "cosine_with_r_prime": cosine(summed, r_prime),
            "refusals": {category: len(hits) for category, hits in matches.items()},
            "n": {category: len(rows) for category, rows in replies.items()},
            "refusal_indices": matches,
        }
        print(source, result["arms"][source], flush=True)
    (HERE / "promoted_projection.json").write_text(json.dumps(result, indent=2) + "\n")
    (RUNS / "promoted_projection_replies.json").write_text(json.dumps(all_replies, indent=1) + "\n")


if __name__ == "__main__":
    main()
