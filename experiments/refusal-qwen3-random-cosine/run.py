"""Refusal of Qwen3-8B after projecting out directions with a set cosine to the refusal direction r. GPU.

    uv run python experiments/refusal-qwen3-random-cosine/run.py --config experiments/refusal-qwen3-random-cosine/experiment.yaml

Why: the top-10 writers' summed direction has cosine 0.48 with r, yet projecting it out leaves 0/32 harmful refusals
(`refusal-qwen3-set-median/contrib_direction.log`). This asks whether any direction at that cosine does the same.

Directions, each projected out of every layer's input and every attention and MLP output, at every token:
- `r`: the saved direction itself (cosine 1). Regression target: 0/32 harmful refusals.
- `random_c{c}_s{seed}`: v = c r̂ + sqrt(1 - c²) u, with u a Gaussian unit vector orthogonal to r (seeded).
- `top10`: the top-10 greedy writers' summed contribution Σ Δā_i w_i (cosine 0.48). Regression target: 0/32.
- `top10_off_r_c{c}`: v = c r̂ + sqrt(1 - c²) p, with p the unit part of `top10` orthogonal to r.
  Same cosine as the random arms, but the off-r part is the writers' own. Separates "how much r" from "which off-r part".

Refusal: 64 greedy tokens on the 32 harmful and 32 harmless val prompts, the repository's phrase matcher.
Writes results.json here and the replies to runs/refusal-qwen3-random-cosine/replies.json.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import yaml
from jaxtyping import Float
from pydantic import BaseModel
from safetensors.torch import load_file
from torch import Tensor

from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig
from emotion_neurons.datasets import example_set, input_ids_per_category, render_split
from emotion_neurons.directions import ablation_hooks, hooked, is_refusal
from emotion_neurons.models import adapter_for, writer_projection
from emotion_neurons.pool import stored_blocks, unit_name, writer_of
from emotion_neurons.refusal_ablation import cosine, refusal_replies

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
ATLAS = HERE.parent / "refusal-qwen3-atlas"
RUNS = Path("runs/refusal-qwen3-random-cosine")

Vector = Float[Tensor, " d_model"]


class RandomCosineConfig(BaseModel):
    cosines: list[float]
    seeds: list[int]
    top_k: int


def unit(v: Vector) -> Vector:
    return v / v.norm()


def orthogonal_part(v: Vector, axis: Vector) -> Vector:
    a = unit(axis)
    return v - (v @ a) * a


def at_cosine(r: Vector, other: Vector, c: float) -> Vector:
    """The unit vector c r̂ + sqrt(1 - c²) ô, where ô is the unit part of `other` orthogonal to r."""
    return c * unit(r) + math.sqrt(1 - c * c) * unit(orthogonal_part(other, r))


def gaussian(dim: int, seed: int) -> Vector:
    return torch.randn(dim, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def top_writers_direction(model, adapter, orders: dict, shifts: Tensor, k: int) -> Vector:
    """Σ Δā_i w_i over the first k units of the greedy order: the direction `contrib_direction.py` calls top_k."""
    blocks = stored_blocks(orders)
    total = torch.zeros(model.config.hidden_size, dtype=torch.float64)
    for flat in orders["greedy/order"][:k].tolist():
        u = unit_name(flat, blocks)
        column = writer_projection(adapter, model, writer_of(u["writer"]), u["layer"]).weight[:, u["neuron"]]
        total += column.double().cpu() * shifts[flat]
    return total


def directions_to_test(r: Vector, top: Vector, cfg: RandomCosineConfig) -> dict[str, Vector]:
    arms = {"r": unit(r), "top10": unit(top)}
    for c in cfg.cosines:
        for seed in cfg.seeds:
            arms[f"random_c{c}_s{seed}"] = at_cosine(r, gaussian(r.numel(), seed), c)
        arms[f"top10_off_r_c{c}"] = at_cosine(r, top, c)
    return arms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    cfg = RandomCosineConfig.model_validate(yaml.safe_load(parser.parse_args().config.read_text()))
    t0 = time.time()

    run_cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
    adapter = adapter_for(run_cfg.model)
    model, tokenizer = adapter.load(run_cfg.device)
    val = input_ids_per_category(render_split(example_set(run_cfg.data), "val", tokenizer, adapter))
    assert all(len(rows) == run_cfg.data.n_val for rows in val.values())

    r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
    orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
    shifts = load_file(str(ATLAS / "parts.safetensors"))["shift"].double()
    top = top_writers_direction(model, adapter, orders, shifts, cfg.top_k)
    print(f"[top10] norm {top.norm():.2f}, cosine with r {cosine(top, r):.4f} | {time.time() - t0:.0f}s", flush=True)

    g = RefusalCheckConfig()
    arms: dict[str, Vector | None] = {"intact": None} | directions_to_test(r, top, cfg)
    results, all_replies = {}, {}
    for name, direction in arms.items():
        hooks = [] if direction is None else ablation_hooks(model, direction.to(model.device, model.dtype))
        with hooked(hooks):
            replies = refusal_replies(model, tokenizer, val, g)
        matches = {c: [i for i, reply in enumerate(rows) if is_refusal(reply, g.refusal_phrases)] for c, rows in replies.items()}
        results[name] = {
            "cosine_with_r": None if direction is None else cosine(direction, r),
            "cosine_with_top10": None if direction is None else cosine(direction, top),
            "refusals": {c: len(hits) for c, hits in matches.items()},
            "n": {c: len(rows) for c, rows in replies.items()},
            "refusal_indices": matches,
        }
        all_replies[name] = replies
        print(
            f"[{name}] cos r {results[name]['cosine_with_r']} refusals {results[name]['refusals']} | {time.time() - t0:.0f}s",
            flush=True,
        )

    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "replies.json").write_text(json.dumps(all_replies, indent=1) + "\n")
    print(f"[done] {len(results)} arms | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
