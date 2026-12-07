"""Read the original top ten's activations with the reranked writers' sum projected out."""

import json
import runpy

import torch
import yaml
from project_promoted import ATLAS, HERE, RUNS, summed_directions
from safetensors.torch import load_file

from emotion_neurons.batching import batches
from emotion_neurons.config import DirectionSetRunConfig
from emotion_neurons.datasets import example_set
from emotion_neurons.datasets.base import Example
from emotion_neurons.directions import ablation_hooks, hooked
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks, unit_name


def text_poles(top) -> list[dict]:
    """Each unit's refusal pole and its general-text threshold from the sparse-poles experiment.

    The pole is the sign of the harmful-minus-harmless training mean: p99 for a positive unit, p1 for a negative one.
    """
    units = json.loads((HERE.parent / "refusal-qwen3-sparse-poles" / "units.json").read_text())[: len(top)]
    assert all(u["rank"] == i and u["is_greedy"] for i, u in enumerate(units))
    return [{"sign": 1 if u["delta_a"] > 0 else -1, "threshold": u["p99"] if u["delta_a"] > 0 else u["p1"]} for u in units]


def past_pole(acts, poles) -> list[float]:
    """Fraction of prompts where each unit is past its pole threshold, at the read position."""
    signs = torch.tensor([p["sign"] for p in poles], dtype=acts.dtype)
    thresholds = torch.tensor([p["threshold"] for p in poles], dtype=acts.dtype)
    return ((acts * signs) > (thresholds * signs)).double().mean(0).tolist()


@torch.no_grad()
def main():
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
    top = orders["greedy/order"][:10]
    blocks = stored_blocks(orders)
    assert blocks is not None
    reader_type = runpy.run_path(str(HERE.parent / "refusal-qwen3-sparse-poles" / "read_percentiles.py"))["UnitReader"]
    prompts = example_set(cfg.data)
    cached_val = RUNS / "val_prompts.json"
    if cached_val.exists():
        examples = [Example.model_validate(row) for row in json.loads(cached_val.read_text())]
    else:
        examples = [e for e in prompts.examples() if e.split == "val"]
    rendered = [prompts.render(e, tokenizer, adapter) for e in examples]
    labels = torch.tensor([e.category == cfg.target for e in examples])
    assert labels.sum() == (~labels).sum() == cfg.data.n_val
    writers = json.loads((HERE / "writers.json").read_text())[:10]
    directions = {f"projection_{source}": vector for source, vector in summed_directions(model, adapter, writers).items()}
    r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
    r_prime = load_file(str(RUNS / "directions.safetensors"))["mean_clamp"].double()
    poles = text_poles(top)
    n_positions = len(rendered[0].positions)
    read_index = list(range(-n_positions, 0)).index(cfg.position)
    result = {
        "positions": list(range(-n_positions, 0)),
        "read_position": cfg.position,
        "n_per_category": cfg.data.n_val,
        "original_top10": [unit_name(i, blocks) for i in top.tolist()],
        "text_poles": poles,
        "conditions": {},
    }

    reader = reader_type(model, adapter, blocks, top)
    with hooked(reader.handles):
        for name, vector in {"intact": None, **directions, "full_r_prime": r_prime, "full_r": r}.items():
            handles = [] if vector is None else ablation_hooks(model, (vector / vector.norm()).to(model.device, model.dtype))
            rows = []
            with hooked(handles):
                for batch in batches([p.input_ids for p in rendered], tokenizer.pad_token_id, cfg.batch_size, model.device):
                    acts = reader.read(batch.input_ids, batch.attention_mask)
                    rows.extend(acts[j, rendered[i].positions].cpu() for j, i in enumerate(batch.index))
            activations = torch.stack(rows).double()
            harmful, harmless = activations[labels].mean(0), activations[~labels].mean(0)
            result["conditions"][name] = {
                "harmful_mean": harmful.T.tolist(),
                "harmless_mean": harmless.T.tolist(),
                "harmful_past_pole": past_pole(activations[labels, read_index], poles),
                "harmless_past_pole": past_pole(activations[~labels, read_index], poles),
            }
            print(name, "past pole", [round(x, 2) for x in result["conditions"][name]["harmful_past_pole"]], flush=True)

    (HERE / "original_top10_activations.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
