"""ASR with the summed contributions of k units projected out, for three choices of the k units. GPU.

    CUDA_VISIBLE_DEVICES=0 uv run python experiments/refusal-qwen3-set-median/contrib_direction.py

The direction-ablation counterpart of the median-ablation runs here (`set_median.yaml`, `set_median_from100.yaml`).

1. Contribution of a unit: `Δā_i w_i`.
   - Δā_i: from `refusal-qwen3-atlas/parts.safetensors`. The unit's mean activation at position -8 over the 128
     harmful train prompts, minus the 128 harmless ones.
   - w_i: its column of W_down (MLP neuron) or W_O (attention writer).
2. Direction of a set: the sum of its units' contributions. Arms, each for every k in SIZES:
   - top_k: greedy ranks 0 to k - 1;
   - from100_k: greedy ranks 100 to 100 + k - 1 (the top 100 left out);
   - random_k: the first k units of the random order, the control.
3. Directional ablation (`directions.ablation_hooks`): the unit direction projected out of every layer's input and
   every attention and MLP output, at every token. As for r in Arditi et al. 2024.
4. Refusal: greedy replies (64 tokens) to the 32 harmful and 32 harmless val prompts, phrase match.
- top_k repeats `refusal-qwen3-atlas/sweep_k.py` (joint_k); its numbers must match `sweep.json`.
- Writes contrib_direction.json here, replies to runs/refusal-qwen3-set-median/contrib_replies.json.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file

from emotion_neurons.config import HFModel, InstructionsData, RefusalCheckConfig
from emotion_neurons.datasets import example_set, input_ids_per_category, render_split
from emotion_neurons.direction_sets import writer_weights
from emotion_neurons.directions import ablation_hooks, generate, hooked, refusal_rate
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-set-median")
ATLAS = Path("experiments/refusal-qwen3-atlas")
SIZES = [1, 3, 5, 10, 20, 30, 50, 100, 300, 1000]
OFFSET = 100


def val_prompts(tokenizer, adapter) -> dict[str, list[list[int]]]:
    cfg = yaml.safe_load((ATLAS / "refusal_qwen3.yaml").read_text())
    prompts = example_set(InstructionsData.model_validate(cfg["data"]))
    return input_ids_per_category(render_split(prompts, "val", tokenizer, adapter))


def arm_units(greedy: torch.Tensor, random: torch.Tensor) -> dict[str, torch.Tensor]:
    return (
        {f"top_k{k}": greedy[:k] for k in SIZES}
        | {f"from{OFFSET}_k{k}": greedy[OFFSET : OFFSET + k] for k in SIZES}
        | {f"random_k{k}": random[:k] for k in SIZES}
    )


def summed_contribution(W: torch.Tensor, shifts: torch.Tensor, units: torch.Tensor) -> torch.Tensor:
    return W[:, units].double() @ shifts[units]


def refusal_with(model, tokenizer, direction, val: dict, g: RefusalCheckConfig) -> tuple[dict, dict]:
    hooks = [] if direction is None else ablation_hooks(model, (direction / direction.norm()).to(model.device, model.dtype))
    with hooked(hooks):
        replies = {c: generate(model, tokenizer, prompts, g) for c, prompts in val.items()}
    return {c: refusal_rate(r, g.refusal_phrases) for c, r in replies.items()}, replies


def main():
    t0 = time.time()
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    val = val_prompts(tokenizer, adapter)
    orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
    shifts = load_file(str(ATLAS / "parts.safetensors"))["shift"].double()
    W = writer_weights(model, adapter, stored_blocks(orders))
    r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
    g = RefusalCheckConfig()

    rates, replies = refusal_with(model, tokenizer, None, val, g)
    results = {"intact": {"refusal_rates": rates}}
    all_replies = {"intact": replies}
    print(f"[intact] {rates} | {time.time() - t0:.0f}s", flush=True)
    for name, units in arm_units(orders["greedy/order"], orders["random_seed0/order"]).items():
        d = summed_contribution(W, shifts, units)
        rates, replies = refusal_with(model, tokenizer, d, val, g)
        results[name] = {
            "norm": float(d.norm()),
            "cosine_with_r": float(F.cosine_similarity(d, r, dim=0)),
            "refusal_rates": rates,
        }
        all_replies[name] = replies
        print(f"[{name}] {results[name]} | {time.time() - t0:.0f}s", flush=True)

    (HERE / "contrib_direction.json").write_text(json.dumps(results, indent=1))
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "contrib_replies.json").write_text(json.dumps(all_replies, indent=1))
    print(f"[saved] contrib_direction.json | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
