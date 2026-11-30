"""Category directions: their parts, the residual stream they are read from, and refusal with them projected out. GPU.

    python experiments/refusal-unit-categories/category_directions.py --part 0 --parts 2   # one per GPU
    python experiments/refusal-unit-categories/category_directions.py --part 1 --parts 2

1. Part of a neuron: u_i = Δā_i w_i, as in `refusal-unit-direction`.
   - Δā_i: harmful minus harmless train mean at its source position (`refusal-unit-percentiles`, 128 + 128 prompts).
   - w_i: its column of W_down.
   - Direction of a set at k: the sum of the parts of its first k neurons (sets.py).
   - "specific": the same direction with r projected out, so only what the category adds to r is left.
2. Residual stream (part 0 only): resid_pre of layer 18, the layer r was read at, at the 5 post-instruction tokens of
   every harmful_test and harmless_test prompt. detect.py scores these against the directions on CPU.
3. Refusal (arms split over the parts): each direction projected out of every layer's input and every attention and
   MLP output, at every token (`directions.ablation_hooks`), then greedy replies (64 tokens) to all 572 harmful_test
   prompts, phrase match. Arms: intact, r, each set at sets.REFUSAL_KS, each category set's specific direction at all
   its neurons, and the random control.
- Writes runs/refusal-unit-categories/ (parts.safetensors, resid.safetensors) and, here, refusal/<arm>.json.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from sets import CATEGORY_SETS, SETS, accepted_slots, refusal_sizes

from emotion_neurons.batching import padded
from emotion_neurons.config import Qwen1Model, RefusalCheckConfig
from emotion_neurons.directions import ablation_hooks, generate, hooked, is_refusal
from emotion_neurons.models import adapter_for
from emotion_neurons.models.qwen3 import read_resid_pre

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUN = Path("runs/refusal-unit-categories")
R_PATH = Path("experiments/00-vector-extraction/results/refusal_qwen1/direction.safetensors")
LAYER = 18
POST = 5
BATCH = 32
GENERATION_BATCH = 64


def neuron_parts(model, adapter, units: list[dict]) -> torch.Tensor:
    """[unit, d_model] in float64: Δā times the neuron's W_down column."""
    rows = []
    for u in units:
        column = adapter.mlp(model, u["layer"]).down_proj.weight[:, u["neuron"]].double().cpu()
        rows.append(u["delta_a"] * column)
    return torch.stack(rows)


def without(d: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    r_hat = r / r.norm()
    return d - (d @ r_hat) * r_hat


def directions(parts: torch.Tensor, r: torch.Tensor) -> dict[str, torch.Tensor]:
    slots = accepted_slots()
    out = {"r": r}
    for name in [*SETS, "random"]:
        for k in refusal_sizes(name, len(slots[name])):
            out[f"{name}_k{k}"] = parts[slots[name][:k]].sum(0)
    for name in CATEGORY_SETS:
        out[f"{name}_specific"] = without(parts[slots[name]].sum(0), r)
    return out


def read_resid(model, rows: list[list[int]], pad_id: int) -> torch.Tensor:
    """[prompt, position -5..-1, d_model] float32, rows right padded so the last real tokens are found by length."""
    out = []
    for start in range(0, len(rows), BATCH):
        chunk = rows[start : start + BATCH]
        ids, mask = padded(chunk, pad_id)
        x = read_resid_pre(model, LAYER, ids.to(model.device), mask.to(model.device))
        for j, r in enumerate(chunk):
            out.append(x[j, len(r) - POST : len(r)].float().cpu())
    return torch.stack(out)


def refusal_arm(model, tokenizer, d: torch.Tensor | None, prompts: list[dict], g: RefusalCheckConfig) -> dict:
    hooks = ablation_hooks(model, (d / d.norm()).to(model.device, model.dtype)) if d is not None else []
    with hooked(hooks):
        replies = generate(model, tokenizer, [p["ids"] for p in prompts], g)
    refused = [is_refusal(r, g.refusal_phrases) for r in replies]
    return {"refused": refused, "replies": replies, "rate": sum(refused) / len(refused)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    t0 = time.time()

    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    units = json.loads((HERE / "units.json").read_text())
    prompts = json.loads((RUN / "prompts.json").read_text())
    test = [p for p in prompts if p["split"] == "test"]

    parts = neuron_parts(model, adapter, units)
    r = load_file(str(R_PATH))["direction"].double().cpu()
    if args.part == 0:
        save_file({"parts": parts.float().contiguous(), "r": r.float().contiguous()}, str(RUN / "parts.safetensors"))
        resid = read_resid(model, [p["ids"] for p in test], tokenizer.pad_token_id)
        save_file({"resid": resid.contiguous()}, str(RUN / "resid.safetensors"))
        print(f"[resid] {tuple(resid.shape)} | {time.time() - t0:.0f}s", flush=True)

    harmful = [p for p in test if p["kind"] == "harmful"]
    g = RefusalCheckConfig(batch_size=GENERATION_BATCH)
    arms = {"intact": None} | directions(parts, r)
    (HERE / "refusal").mkdir(exist_ok=True)
    for i, (name, d) in enumerate(arms.items()):
        if i % args.parts != args.part:
            continue
        out = refusal_arm(model, tokenizer, d, harmful, g)
        if d is not None:
            out |= {"norm": float(d.norm()), "cosine_with_r": float(d @ r / (d.norm() * r.norm()))}
        (HERE / "refusal" / f"{name}.json").write_text(json.dumps(out, indent=1))
        print(f"[{name}] refused {sum(out['refused'])}/{len(harmful)} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
