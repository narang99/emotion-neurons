"""MLP neurons picked at the instruction's own tokens: their pole depth and activations. GPU.

    python experiments/refusal-unit-categories/read_inst.py

- Why: every unit so far was picked at the 5 template tokens after the instruction (merged post5 order). The kind of
  harm is in the instruction's words, so units that carry the refusal direction there may carry the category too.
- Candidates: the MLP neurons among the first 5000 units of `refusal-multi-position/merged_last10`, whose source
  position (largest greedy gain over positions -1 to -10) is an instruction token, -6 to -10. Not in the other pools.
  - Position -6 is the instruction's last token, -10 its fifth from last: different words in each prompt.
- Δā and pole depth as in read_attention.py, at the source position, with prompt activations at the last 10 tokens.
- Kept: depth >= 97 (the wider pool's band).
- Writes runs/refusal-unit-categories-inst/ in the layout of read_more.py; prompt_acts is [prompt, position -10..-1, unit].
"""

import json
import time
from pathlib import Path

import torch
from read_attention import kept_tokens, read_rows, step_gains
from read_units import UnitReader
from safetensors.torch import load_file, save_file

from emotion_neurons.config import Qwen1Model
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks, unit_name

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
MULTI = HERE.parent / "refusal-multi-position"
MLP_RUN = Path("runs/refusal-unit-categories")
OTHER_RUNS = [Path("runs/refusal-unit-categories"), Path("runs/refusal-unit-categories-mlp2")]
OUT = Path("runs/refusal-unit-categories-inst")
N_MERGED, LAST, MIN_POLE_DEPTH = 5000, 10, 97.0


def source_positions_10(n_units: int) -> torch.Tensor:
    gain = torch.full((n_units,), -torch.inf, dtype=torch.float64)
    source = torch.zeros(n_units, dtype=torch.long)
    for p in range(1, LAST + 1):
        t = load_file(str(MULTI / f"order_pos{p}" / "orders.safetensors"))
        order, g = t["greedy/order"], step_gains(t["greedy/rebuilt"])
        better = g > gain[order]
        gain[order[better]] = g[better]
        source[order[better]] = p
    return source


def taken() -> set[tuple[int, int]]:
    out = set()
    for run in OTHER_RUNS:
        for u in json.loads((run / "units.json").read_text()):
            out.add((u["layer"], u["neuron"]))
    return out


def instruction_units() -> list[dict]:
    t = load_file(str(MULTI / "merged_last10" / "orders.safetensors"))
    blocks = stored_blocks(t)
    source = source_positions_10(sum(b.width for b in blocks))
    skip = taken()
    units = []
    for rank, index in enumerate(t["merged/order"].tolist()[:N_MERGED]):
        u = unit_name(index, blocks)
        p = int(source[index])
        if u["writer"] == "mlp" and p >= 6 and (u["layer"], u["neuron"]) not in skip:
            units.append(
                {
                    "id": f"i{len(units)}",
                    "inst_rank": len(units),
                    "merged_rank": rank,
                    "layer": u["layer"],
                    "neuron": u["neuron"],
                    "position": -p,
                }
            )
    return units


def pole_depths(units: list[dict], prompt_acts: torch.Tensor, prompts: list[dict], text: torch.Tensor) -> None:
    harmful = torch.tensor([p["kind"] == "harmful" and p["split"] == "train" for p in prompts])
    harmless = torch.tensor([p["kind"] == "harmless" and p["split"] == "train" for p in prompts])
    for slot, u in enumerate(units):
        at = prompt_acts[:, LAST + u["position"], slot].float()
        delta = float(at[harmful].mean() - at[harmless].mean())
        sign = 1 if delta > 0 else -1
        values = (sign * text[:, slot].float()).sort().values
        median = sign * float(at[harmful].median())
        depth = 100 * float(torch.searchsorted(values, torch.tensor([median])).item()) / len(values)
        u |= {"delta_a": delta, "sign": sign, "pole_depth": depth, "kept": depth >= MIN_POLE_DEPTH}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    units = instruction_units()
    print(f"[candidates] {len(units)}", flush=True)
    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    reader = UnitReader(model, adapter, units)
    prompts = json.loads((MLP_RUN / "prompts.json").read_text())
    prompt_acts = read_rows(reader, [p["ids"] for p in prompts], tokenizer.pad_token_id, model.device, last=LAST)
    windows = json.loads((MLP_RUN / "text.json").read_text())
    text = read_rows(reader, [w["ids"] for w in windows], tokenizer.pad_token_id, model.device)
    print(f"[text] {tuple(text.shape)} | {time.time() - t0:.0f}s", flush=True)
    pole_depths(units, prompt_acts, prompts, text[kept_tokens(windows)])
    kept = [i for i, u in enumerate(units) if u["kept"]]
    parts = torch.stack(
        [
            units[i]["delta_a"] * adapter.mlp(model, units[i]["layer"]).down_proj.weight[:, units[i]["neuron"]].double().cpu()
            for i in kept
        ]
    )
    (OUT / "units.json").write_text(json.dumps(units, indent=1))
    save_file({"acts": prompt_acts[:, :, kept].contiguous()}, str(OUT / "prompt_acts.safetensors"))
    save_file({"acts": text[:, kept].contiguous()}, str(OUT / "text_acts.safetensors"))
    save_file({"parts": parts.float().contiguous()}, str(OUT / "parts.safetensors"))
    depths = torch.tensor([u["pole_depth"] for u in units])
    print(
        f"[kept] {len(kept)} of {len(units)} at depth >= {MIN_POLE_DEPTH}; median depth {float(depths.median()):.1f} | {time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
