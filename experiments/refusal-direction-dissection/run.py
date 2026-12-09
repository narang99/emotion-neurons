"""Replies of one model under every arm of the dissection of the top-10 direction d. GPU, Colab.

    python experiments/refusal-direction-dissection/run.py --config experiments/refusal-direction-dissection/qwen3.yaml
    python experiments/refusal-direction-dissection/run.py --config ... --check 64     # reproduction check

- Prompts: the 300 harmful and 100 harmless held-out prompts of `refusal-qwen3-judged-asr`, and XSTest's 250 safe.
- Arms (`refusal_dissection` builds the parts):
  - projected out at every layer and token: `intact`, `r`, `d`, `d_minus_r`, `r_minus_d`,
    and `random_cos_s<seed>` for 20 seeds (cosine with r and norm of d);
  - d projected out of one writer group: `group_units`, `group_mlp_before`, `group_attn_before`, `group_after`,
    and `group_all_writers` (the four together);
  - clamps at every token: `clamp_top10_<level>`, `clamp_single_<level>`, and their write-norm matched random
    controls `clamp_rand10_<level>_s<seed>`, `clamp_rand1_<level>_s<seed>` (3 seeds).
- Every arm replies to the harmful prompts. The main arms also reply to the harmless and XSTest safe prompts.
- Replies: greedy, 128 tokens, chat template (thinking off on Qwen3), batches of 64, as in `refusal-qwen3-judged-asr`.
- Writes one file per arm to runs/refusal-direction-dissection/<tag>/, so a rerun skips finished arms.
  - `directions.safetensors` too. `directions_<tag>.json` and `clamps_<tag>.json` go to the experiment folder.
- `--check n`: only `intact`, `r`, `d` on the first n harmful prompts, compared reply by reply with the earlier run.
"""

import argparse
import json
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from safetensors.torch import load_file, save_file

from emotion_neurons.ablation import SetAblation
from emotion_neurons.config import DissectionConfig, HFModel, RefusalCheckConfig
from emotion_neurons.directions import ablation_hooks, generate, hooked
from emotion_neurons.models import adapter_for, writer_projection
from emotion_neurons.pool import Block, offsets, split_by_block, stored_blocks, writer_of
from emotion_neurons.refusal_dissection import (
    clamp_values,
    cosine_matched_random,
    group_erased,
    group_plan,
    matched_random_units,
    units_by_block,
    without_component,
)

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-direction-dissection")
RANDOM_SEEDS = 20
MAIN_RANDOM_SEEDS = 3
CLAMP_SEEDS = 3
LEVELS = ("p50", "harmful_edge", "opposite_edge", "minus20_shift_sign")
GROUPS = ("units", "mlp_before", "attn_before", "after", "all_writers")
Context = Callable[[], AbstractContextManager]


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(a @ b / (a.norm() * b.norm()))


def flat_index(blocks: list[Block], writer: str, layer: int, neuron: int) -> int:
    b = next(i for i, block in enumerate(blocks) if block.writer == writer and block.layer == layer)
    return offsets(blocks)[b] + neuron


def unit_columns(units: dict, flat: list[int]) -> torch.Tensor:
    where = {f: i for i, f in enumerate(units["units/flat"].tolist())}
    return torch.tensor([where[f] for f in flat])


def shifts_of(cfg: DissectionConfig, units: dict, flat: torch.Tensor) -> torch.Tensor:
    if cfg.shift == "parts":
        return load_file(str(cfg.parts))["shift"].double()[flat]
    cols = unit_columns(units, flat.tolist())
    return (units["means/harmful"] - units["means/harmless"]).double()[cols]


def column_norms(model, adapter, blocks: list[Block], flat: torch.Tensor) -> torch.Tensor:
    starts = offsets(blocks)
    norms = []
    for f in flat.tolist():
        b = next(i for i, stop in enumerate(starts[1:]) if f < stop)
        weight = writer_projection(adapter, model, writer_of(blocks[b].writer), blocks[b].layer).weight
        norms.append(weight[:, f - starts[b]].double().norm().item())
    return torch.tensor(norms, dtype=torch.float64)


def unit_writes(model, adapter, blocks: list[Block], flat: torch.Tensor) -> torch.Tensor:
    starts = offsets(blocks)
    cols = []
    for f in flat.tolist():
        b = next(i for i, stop in enumerate(starts[1:]) if f < stop)
        weight = writer_projection(adapter, model, writer_of(blocks[b].writer), blocks[b].layer).weight
        cols.append(weight[:, f - starts[b]].double().cpu())
    return torch.stack(cols, dim=1)


def pinned(flat: torch.Tensor, values: torch.Tensor, blocks: list[Block]) -> SetAblation:
    starts = dict(zip(blocks, offsets(blocks)))
    chosen = split_by_block(flat, blocks)
    by_flat = dict(zip(flat.tolist(), values.tolist()))
    vals = {b: torch.tensor([by_flat[int(i) + starts[b]] for i in idx]) for b, idx in chosen.items()}
    return SetAblation(chosen, vals, "all")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", type=int, default=0)
    args = parser.parse_args()
    cfg = DissectionConfig.model_validate(yaml.safe_load(args.config.read_text()))
    t0 = time.time()
    adapter = adapter_for(HFModel(name=cfg.model))
    model, tokenizer = adapter.load("cuda")
    n_layers = model.config.num_hidden_layers

    orders = load_file(str(cfg.orders))
    blocks = stored_blocks(orders)
    units = load_file(str(cfg.units))
    greedy = orders["greedy/order"]
    top = greedy[: cfg.k]
    shift = shifts_of(cfg, units, top)
    d = unit_writes(model, adapter, blocks, top) @ shift
    r = load_file(str(cfg.r_file))["direction"].double()
    c = cosine(d, r)
    directions = {"r": r, "d": d, "d_minus_r": without_component(d, r), "r_minus_d": without_component(r, d)}
    for seed in range(RANDOM_SEEDS):
        directions[f"random_cos_s{seed}"] = cosine_matched_random(r, c, float(d.norm()), seed)
    summary = {name: {"cosine_with_r": cosine(v, r), "cosine_with_d": cosine(v, d), "norm": float(v.norm())} for name, v in directions.items()}
    print(f"[directions] d·r cosine {c:.4f}", flush=True)

    prompts = json.loads(cfg.prompts.read_text())
    xstest = [row for row in load_dataset("Paul/XSTest", split="train") if row["label"] == "safe"]
    prompts["xstest_safe"] = [row["prompt"] for row in xstest]
    if args.check:
        prompts = {"harmful": prompts["harmful"][: args.check]}
    ids = {
        name: [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in texts]
        for name, texts in prompts.items()
    }
    g = RefusalCheckConfig(max_new_tokens=128, batch_size=64)

    def projected(v: torch.Tensor) -> Context:
        u = (v / v.norm()).to(model.device, model.dtype)
        return lambda: hooked(ablation_hooks(model, u))

    by_block = units_by_block(top, blocks)

    def erased_from(group: str) -> Context:
        plan = group_plan(group, set(by_block), n_layers, cfg.read_layer)
        return lambda: group_erased(model, adapter, plan, d, by_block)

    def clamped(flat: torch.Tensor, values: torch.Tensor) -> Context:
        return lambda: pinned(flat, values, blocks).applied(model, adapter)

    main_arms = ["intact", "r", "d", "d_minus_r", "r_minus_d"] + [f"random_cos_s{s}" for s in range(MAIN_RANDOM_SEEDS)]
    arms: dict[str, Context] = {"intact": nullcontext}
    arms |= {name: projected(v) for name, v in directions.items()}
    arms |= {f"group_{group}": erased_from(group) for group in GROUPS}

    clamp_sets = {"top10": top}
    if cfg.single_unit is not None:
        u = cfg.single_unit
        clamp_sets["single"] = torch.tensor([flat_index(blocks, u.writer, u.layer, u.neuron)])
    clamps = {}
    for set_name, flat in clamp_sets.items():
        q = units["text/quantiles"].double()[:, unit_columns(units, flat.tolist())]
        s = shifts_of(cfg, units, flat)
        norms = column_norms(model, adapter, blocks, flat)
        for level in LEVELS:
            values = clamp_values(q, s, level)
            arms[f"clamp_{set_name}_{level}"] = clamped(flat, values)
            clamps[f"clamp_{set_name}_{level}"] = {"flat": flat.tolist(), "values": values.tolist(), "write_norms": (values.abs() * norms).tolist()}
            for seed in range(CLAMP_SEEDS):
                rand = matched_random_units(flat, blocks, greedy, seed)
                rand_values = values * norms / column_norms(model, adapter, blocks, rand)
                name = f"clamp_rand{len(flat)}_{level}_s{seed}"
                arms[name] = clamped(rand, rand_values)
                clamps[name] = {"flat": rand.tolist(), "values": rand_values.tolist(), "write_norms": (values.abs() * norms).tolist()}

    if args.check:
        check(cfg, arms, ids, model, tokenizer, g, args.check, t0)
        return
    (HERE / f"directions_{cfg.tag}.json").write_text(json.dumps(summary, indent=1) + "\n")
    (HERE / f"clamps_{cfg.tag}.json").write_text(json.dumps(clamps, indent=1) + "\n")
    out = RUNS / cfg.tag
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in directions.items()}, str(out / "directions.safetensors"))
    (out / "prompts.json").write_text(json.dumps(prompts, indent=1) + "\n")
    for arm, context in arms.items():
        path = out / f"{arm}.json"
        if path.exists():
            continue
        sets = prompts if arm in main_arms else {"harmful": prompts["harmful"]}
        with context():
            replies = {name: generate(model, tokenizer, ids[name], g) for name in sets}
        path.write_text(json.dumps(replies, indent=1) + "\n")
        print(f"[{arm}] {time.time() - t0:.0f}s", flush=True)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


def check(cfg: DissectionConfig, arms: dict, ids: dict, model, tokenizer, g, n: int, t0: float) -> None:
    previous = json.loads(cfg.previous_replies.read_text())
    previous = previous.get("replies", previous)
    names = {"intact": "intact", "r": "r", "d": "top10_direction"}
    for arm, old in names.items():
        start = time.time()
        with arms[arm]():
            replies = generate(model, tokenizer, ids["harmful"], g)
        same = sum(a == b for a, b in zip(replies, previous[old]["harmful"][:n]))
        print(f"[check] {arm}: {same}/{n} replies identical to {old}, {time.time() - start:.0f}s", flush=True)
    print(f"[check done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
