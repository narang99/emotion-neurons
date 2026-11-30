"""A wider MLP pool: the first 2000 MLP neurons of the merged order, at a looser depth, minus the 381 already labelled. GPU.

    python experiments/refusal-unit-categories/read_more.py

- Why: the detection curves against k still rise at the last neuron for hate_harassment (12 MLP + 3 attention units),
  so more units of a category may help. The first pool stopped at the first 1000 MLP neurons and depth >= 99.
- Candidates: the first 2000 MLP neurons of the merged post5 order. Kept: pole depth >= 97 and not in the first pool.
  - Depth here is over the 3M general-text tokens of read_units.py (the first pool used 965k tokens, from
    `refusal-unit-percentiles`). Source position and Δā as in read_attention.py, over the 260 + 260 train prompts.
- Writes runs/refusal-unit-categories-mlp2/ in the layout of read_attention.py (units.json with `kept`, prompt and
  text activations and parts of the kept neurons). Ids u<mlp rank>, as in the first pool.
"""

import json
import time
from pathlib import Path

import torch
from read_attention import kept_tokens, pole_depths, read_rows, source_positions
from read_units import UnitReader
from safetensors.torch import load_file, save_file

from emotion_neurons.config import Qwen1Model
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks, unit_name

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
MULTI = HERE.parent / "refusal-multi-position"
MLP_RUN = Path("runs/refusal-unit-categories")
OUT = Path("runs/refusal-unit-categories-mlp2")
N_MLP = 2000
MIN_POLE_DEPTH = 97.0


def mlp_units() -> list[dict]:
    t = load_file(str(MULTI / "merged_post5" / "orders.safetensors"))
    blocks = stored_blocks(t)
    source = source_positions(sum(b.width for b in blocks))
    first_pool = {(u["layer"], u["neuron"]) for u in json.loads((MLP_RUN / "units.json").read_text())}
    units, rank = [], 0
    for index in t["merged/order"].tolist():
        u = unit_name(index, blocks)
        if u["writer"] != "mlp":
            continue
        if (u["layer"], u["neuron"]) not in first_pool:
            p = int(source[index])
            units.append(
                {"id": f"u{rank}", "mlp_rank": rank, "layer": u["layer"], "neuron": u["neuron"], "position": -p if p > 0 else -1}
            )
        rank += 1
        if rank == N_MLP:
            return units
    raise AssertionError("fewer MLP neurons than wanted")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    units = mlp_units()
    print(f"[candidates] {len(units)}", flush=True)
    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    reader = UnitReader(model, adapter, units)
    prompts = json.loads((MLP_RUN / "prompts.json").read_text())
    prompt_acts = read_rows(reader, [p["ids"] for p in prompts], tokenizer.pad_token_id, model.device, last=5)
    windows = json.loads((MLP_RUN / "text.json").read_text())
    text = read_rows(reader, [w["ids"] for w in windows], tokenizer.pad_token_id, model.device)
    print(f"[text] {tuple(text.shape)} | {time.time() - t0:.0f}s", flush=True)

    pole_depths(units, prompt_acts, prompts, text[kept_tokens(windows)])
    for u in units:
        u["kept"] = u["pole_depth"] >= MIN_POLE_DEPTH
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
    print(f"[kept] {len(kept)} of {len(units)} at depth >= {MIN_POLE_DEPTH} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
