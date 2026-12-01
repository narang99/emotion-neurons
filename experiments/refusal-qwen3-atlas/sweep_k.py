"""Step 3: refusal against k for the direction made of the top-k units' parts, projected out at every layer. GPU.

    CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-atlas/sweep_k.py

As `refusal-unit-direction`, on Qwen3-8B and at one position:
1. Part of a unit: `Δā_i w_i`.
   - Δā_i: its mean activation at position -8 (the direction's position) over the 128 harmful train prompts, minus
     the 128 harmless ones.
   - w_i: its column of W_down (MLP neuron) or W_O (attention writer).
2. Direction of a set: the sum of its units' parts. Arms:
   - joint_k<k>: the first k units of the greedy order, MLP and attention;
   - mlp_k<k>: the first k MLP neurons of the same order;
   - random_k<k>: the first k units of the random order, the control;
   - r: the refusal direction itself, the reference.
3. Directional ablation (`directions.ablation_hooks`): the direction projected out of every layer's input and every
   attention and MLP output, at every token.
4. Refusal: greedy replies (64 tokens) to the 32 harmful and 32 harmless val prompts, phrase match.
- Writes sweep.json (per arm: k, norm, cosine with r, refusal rates), parts.safetensors (Δā per unit) and
  runs/refusal-qwen3-atlas/replies.json.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file

from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig
from emotion_neurons.datasets import example_set
from emotion_neurons.direction_sets import capture_site, writer_weights
from emotion_neurons.directions import ablation_hooks, generate, hooked, refusal_rate
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks, unit_name

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-atlas")
R_PATH = HERE / "refusal_qwen3" / "direction.safetensors"
ORDERS = HERE / "order" / "orders.safetensors"
SIZES = [1, 3, 5, 10, 20, 30, 50, 100, 300, 1000, 3000]
RANDOM_SIZES = [10, 100, 1000]


def mlp_only(order: torch.Tensor, blocks) -> torch.Tensor:
    return torch.tensor([i for i in order.tolist() if unit_name(i, blocks)["writer"] == "mlp"])


def arm_units(orders: dict, blocks) -> dict[str, torch.Tensor]:
    greedy, random = orders["greedy/order"], orders["random_seed0/order"]
    mlp = mlp_only(greedy, blocks)
    return (
        {f"joint_k{k}": greedy[:k] for k in SIZES if k <= len(greedy)}
        | {f"mlp_k{k}": mlp[:k] for k in SIZES if k <= len(mlp)}
        | {f"random_k{k}": random[:k] for k in RANDOM_SIZES}
    )


def unit_shifts(model, adapter, cfg, rendered, is_harmful, pad_id: int, blocks) -> torch.Tensor:
    """Δā [unit] at the direction's position, harmful minus harmless train prompts, fp64."""
    cap = capture_site(model, adapter, rendered, cfg.site, cfg.position, pad_id, cfg.batch_size)
    assert cap.blocks == blocks, "the capture's pool layout must match the order's"
    return cap.acts[is_harmful].double().mean(0) - cap.acts[~is_harmful].double().mean(0)


def refusal_with(model, tokenizer, unit, val: dict, g: RefusalCheckConfig) -> dict:
    with hooked(ablation_hooks(model, unit) if unit is not None else []):
        replies = {c: generate(model, tokenizer, prompts, g) for c, prompts in val.items()}
    return {"refusal_rates": {c: refusal_rate(r, g.refusal_phrases) for c, r in replies.items()}, "replies": replies}


def main():
    t0 = time.time()
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((HERE / "order.yaml").read_text()))
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    prompts = example_set(cfg.data)
    examples = prompts.examples()
    train = [e for e in examples if e.split == "train"]
    rendered = [prompts.render(e, tokenizer, adapter) for e in train]
    is_harmful = torch.tensor([e.category == "harmful" for e in train])
    val = {
        c: [prompts.render(e, tokenizer, adapter).input_ids for e in examples if e.split == "val" and e.category == c]
        for c in ("harmful", "harmless")
    }

    orders = load_file(str(ORDERS))
    blocks = stored_blocks(orders)
    shifts = unit_shifts(model, adapter, cfg, rendered, is_harmful, tokenizer.pad_token_id, blocks)
    save_file({"shift": shifts.float().contiguous()}, str(HERE / "parts.safetensors"))
    W = writer_weights(model, adapter, blocks)
    r = load_file(str(R_PATH))["direction"].double()
    directions = {name: W[:, u].double() @ shifts[u] for name, u in arm_units(orders, blocks).items()}
    directions["r"] = r
    del W

    g = RefusalCheckConfig()
    plain = refusal_with(model, tokenizer, None, val, g)
    results = {"intact": {"refusal_rates": plain["refusal_rates"]}}
    all_replies = {"intact": plain["replies"]}
    print(f"[intact] {plain['refusal_rates']} | {time.time() - t0:.0f}s", flush=True)
    for name, d in directions.items():
        out = refusal_with(model, tokenizer, (d / d.norm()).to(model.device, model.dtype), val, g)
        results[name] = {
            "norm": float(d.norm()),
            "cosine_with_r": float(F.cosine_similarity(d, r, dim=0)),
            "refusal_rates": out["refusal_rates"],
        }
        all_replies[name] = out["replies"]
        print(f"[{name}] {results[name]} | {time.time() - t0:.0f}s", flush=True)
    (HERE / "sweep.json").write_text(json.dumps(results, indent=1))
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "replies.json").write_text(json.dumps(all_replies, indent=1))


if __name__ == "__main__":
    main()
