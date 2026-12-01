"""Refusal against k for the top-k MLP direction: the parts of the first k MLP neurons of the merged order, summed,
projected out at every layer. GPU.

    python experiments/refusal-unit-direction/sweep_k.py

- Same parts, positions, ablation and refusal check as contrib_direction.py (imported from it).
- Writes sweep.json (per k: norm, cosine with r, refusal rates) and directions/mlp_k<k>.safetensors.
"""

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).parent))
from contrib_direction import R_PATH, SOURCE, contribution, refusal_with, shifts_per_position, source_position  # noqa: E402

from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig
from emotion_neurons.datasets import example_set
from emotion_neurons.direction_sets import writer_weights
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks, unit_name

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
SIZES = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000]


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
    source = source_position(W.shape[1])
    mlp = torch.tensor([i for i in merged["merged/order"].tolist() if unit_name(i, blocks)["writer"] == "mlp"])
    assert len(mlp) >= SIZES[-1], f"{len(mlp)} MLP neurons in the merged order"
    r = load_file(str(R_PATH))["direction"].double()

    g = RefusalCheckConfig()
    out = {"intact": refusal_with(model, tokenizer, None, val, g)["refusal_rates"], "sizes": {}}
    for k in SIZES:
        d = contribution(mlp[:k], source, shifts, W)
        save_file({"direction": d.float().contiguous()}, str(HERE / "directions" / f"mlp_k{k}.safetensors"))
        rates = refusal_with(model, tokenizer, (d / d.norm()).to(model.device, model.dtype), val, g)["refusal_rates"]
        out["sizes"][str(k)] = {
            "norm": float(d.norm()),
            "cosine_with_r": float(F.cosine_similarity(d, r, dim=0)),
            "refusal_rates": rates,
        }
        print(f"[k{k}] {out['sizes'][str(k)]} | {time.time() - t0:.0f}s", flush=True)
    (HERE / "sweep.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
