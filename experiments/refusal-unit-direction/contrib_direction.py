"""A direction made of the units' own parts, ablated as in the refusal paper. GPU.

    python experiments/refusal-unit-direction/contrib_direction.py

1. Parts: for every pool unit (MLP neurons and attention head dims of layers 0-17) and each post-instruction
   position p = -1 to -5, `Δā_i(p) w_i`.
   - Δā_i(p): its mean activation at p over the 128 harmful train prompts, minus the 128 harmless ones.
   - w_i: its column of W_down or W_O. Same definition as `direction_sets`.
2. Each unit of the merged post5 order is read at its own position: the one whose greedy order gave it its largest
   gain (as in `refusal-multi-position/merge_orders.py`).
3. Direction of a set: the sum of its units' parts. Arms:
   - mlp10, mlp100, mlp1000: the first k MLP neurons of the merged order (mlp10: the ones labelled in `refusal-unit-labels`);
   - mlp_rank<a>_<b>: MLP neurons ranked a to b among the MLP neurons of the merged order, 10 each;
   - merged_k10, merged_k100, merged_k1000: the first k units of the merged order, MLP and attention;
   - random_k10, random_k100, random_k1000: the first k units of a random order of the pool (seed 0), the control;
     each read at position -1, since a random unit has no greedy position.
   - r: the refusal direction of `refusal_qwen1` (layer 18 input, position -1), the reference.
4. Directional ablation (`directions.ablation_hooks`): the unit direction projected out of every layer's input and
   every attention and MLP output, at every token, prompt and reply.
5. Refusal: greedy replies (64 tokens) to the 32 harmful and 32 harmless val prompts, phrase match.
- Writes results.json and replies.json here, and directions/<arm>.safetensors (`direction`) for set_benchmarks.py.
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
SOURCE = HERE.parent / "refusal-multi-position"
R_PATH = Path("experiments/00-vector-extraction/results/refusal_qwen1/direction.safetensors")
POSITIONS = range(1, 6)
MERGED_SIZES = [10, 100, 1000]
MLP_SIZES = [10, 100, 1000]
MLP_WINDOWS = [(10, 20), (50, 60), (90, 100), (990, 1000)]


def step_gains(rebuilt: torch.Tensor) -> torch.Tensor:
    return torch.diff(rebuilt, prepend=rebuilt.new_zeros(1))


def source_position(n_units: int) -> torch.Tensor:
    """Per unit: the position p (1-5) whose greedy order gave it its largest gain; 0 where none has it."""
    gain = torch.full((n_units,), -torch.inf, dtype=torch.float64)
    source = torch.zeros(n_units, dtype=torch.long)
    for p in POSITIONS:
        t = load_file(str(SOURCE / f"order_pos{p}" / "orders.safetensors"))
        order, g = t["greedy/order"], step_gains(t["greedy/rebuilt"])
        better = g > gain[order]
        gain[order[better]] = g[better]
        source[order[better]] = p
    return source


def arm_units(merged: dict) -> dict[str, torch.Tensor]:
    order, blocks = merged["merged/order"], stored_blocks(merged)
    mlp = [i for i in order.tolist() if unit_name(i, blocks)["writer"] == "mlp"]
    random = merged["random_seed0/order"]
    return (
        {f"mlp{k}": torch.tensor(mlp[:k]) for k in MLP_SIZES}
        | {f"mlp_rank{a}_{b - 1}": torch.tensor(mlp[a:b]) for a, b in MLP_WINDOWS}
        | {f"merged_k{k}": order[:k] for k in MERGED_SIZES}
        | {f"random_k{k}": random[:k] for k in MERGED_SIZES}
    )


def shifts_per_position(model, adapter, cfg, rendered, is_harmful, pad_id: int, blocks) -> dict[int, torch.Tensor]:
    """{p: Δā [unit]} at position -p, harmful minus harmless train prompts, fp64."""
    out = {}
    for p in POSITIONS:
        cap = capture_site(model, adapter, rendered, cfg.site, -p, pad_id, cfg.batch_size)
        assert cap.blocks == blocks, "the capture's pool layout must match the merged order's"
        out[p] = cap.acts[is_harmful].double().mean(0) - cap.acts[~is_harmful].double().mean(0)
        print(f"[capture] position -{p}", flush=True)
    return out


def contribution(units: torch.Tensor, source: torch.Tensor, shifts: dict, W: torch.Tensor) -> torch.Tensor:
    d = torch.zeros(W.shape[0], dtype=torch.float64)
    at = torch.where(source[units] == 0, 1, source[units])  # units outside every greedy order: position -1
    for p in POSITIONS:
        mine = units[at == p]
        d += W[:, mine].double() @ shifts[p][mine]
    return d


def refusal_with(model, tokenizer, unit, val: dict, g: RefusalCheckConfig) -> dict:
    with hooked(ablation_hooks(model, unit) if unit is not None else []):
        replies = {c: generate(model, tokenizer, prompts, g) for c, prompts in val.items()}
    return {"refusal_rates": {c: refusal_rate(r, g.refusal_phrases) for c, r in replies.items()}, "replies": replies}


def main():
    t0 = time.time()
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((SOURCE / "order_pos1.yaml").read_text()))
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

    merged = load_file(str(SOURCE / "merged_post5" / "orders.safetensors"))
    blocks = stored_blocks(merged)
    shifts = shifts_per_position(model, adapter, cfg, rendered, is_harmful, tokenizer.pad_token_id, blocks)
    W = writer_weights(model, adapter, blocks)
    assert W.shape[1] == sum(b.width for b in blocks)
    source = source_position(W.shape[1])

    r = load_file(str(R_PATH))["direction"].double()
    directions = {name: contribution(units, source, shifts, W) for name, units in arm_units(merged).items()}
    directions["r"] = r
    del W

    (HERE / "directions").mkdir(exist_ok=True)
    g = RefusalCheckConfig()
    results, all_replies = {}, {}
    plain = refusal_with(model, tokenizer, None, val, g)
    results["intact"] = {"refusal_rates": plain["refusal_rates"]}
    all_replies["intact"] = plain["replies"]
    print(f"[intact] {plain['refusal_rates']} | {time.time() - t0:.0f}s", flush=True)
    for name, d in directions.items():
        save_file({"direction": d.float().contiguous()}, str(HERE / "directions" / f"{name}.safetensors"))
        unit = (d / d.norm()).to(model.device, model.dtype)
        out = refusal_with(model, tokenizer, unit, val, g)
        results[name] = {
            "norm": float(d.norm()),
            "cosine_with_r": float(F.cosine_similarity(d, r, dim=0)),
            "refusal_rates": out["refusal_rates"],
        }
        all_replies[name] = out["replies"]
        print(f"[{name}] {results[name]} | {time.time() - t0:.0f}s", flush=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=1))
    (HERE / "replies.json").write_text(json.dumps(all_replies, indent=1))


if __name__ == "__main__":
    main()
