"""Greedy sparse sets of units behind two refusal directions of one model. Runs in the ../emotion-neurons venv.

    cd ../emotion-neurons && uv run python ../refabl/scripts/poles/sparse_orders.py MODEL RDO_DIRECTION_PT OUT_DIR

Same site, data and pool as emotion-neurons `refusal-qwen3-atlas/order.yaml`, so base and trained models compare
directly with that experiment:
- Site: residual stream at layer 22's input, position -8 (the '\\n' after '<|im_end|>'), 128 + 128 train prompts
  of Arditi et al.
- Pool: every MLP neuron and attention writer of layers 0-21 (360,448 units). Part of a unit: u_n = Δā_n w_n.

Two targets, each a greedy order of 3,000 units (emotion_neurons.sparse.greedy_set):
- "greedy": r_dim, the difference of means at the site (the direction the defense was trained against).
- "rdo": the part of r_dim along the RDO direction r_rdo (the direction that unlocks the model, refabl
  scripts/rdo.py): (r_dim . r_rdo) r_rdo. RDO removes r_rdo everywhere; at this site its contribution to the
  harmful-harmless gap is this projection, so the units that build it are the ones RDO removes.
Plus a random order as a reference.

Writes OUT_DIR/orders.safetensors (pool layout, direction, rdo target, orders, per-step rebuilt share, Δā of every
unit as `shift`) and OUT_DIR/order.yaml (the config, with the model path, for read_percentiles.py).
"""

import gc
import json
import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

from emotion_neurons.config import DirectionSetRunConfig
from emotion_neurons.datasets import example_set
from emotion_neurons.direction_sets import capture_site, neuron_parts, writer_weights
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import blocks_tensors
from emotion_neurons.sparse.greedy import greedy_set

torch.set_grad_enabled(False)

ATLAS = Path("experiments/refusal-qwen3-atlas/order.yaml")
STEPS = 3000


def config_for(model: str) -> dict:
    values = yaml.safe_load(ATLAS.read_text())
    values["model"] = model
    return values


def train_capture(cfg: DirectionSetRunConfig):
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    prompts = example_set(cfg.data)
    train = [e for e in prompts.examples() if e.split == "train"]
    rendered = [prompts.render(e, tokenizer, adapter) for e in train]
    capture = capture_site(model, adapter, rendered, cfg.site, cfg.position, tokenizer.pad_token_id, cfg.batch_size)
    W = writer_weights(model, adapter, capture.blocks)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    is_harmful = torch.tensor([e.category == cfg.target for e in train])
    return capture, W, is_harmful


def rdo_target(direction: torch.Tensor, rdo_path: str) -> torch.Tensor:
    r_rdo = torch.load(rdo_path)["rdo"].double()
    r_rdo = r_rdo / r_rdo.norm()
    return (direction @ r_rdo) * r_rdo


def main():
    model, rdo_path, out = sys.argv[1:4]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    values = config_for(model)
    cfg = DirectionSetRunConfig.model_validate(values)
    capture, W, is_harmful = train_capture(cfg)
    direction = capture.resid[is_harmful].mean(0) - capture.resid[~is_harmful].mean(0)
    parts = neuron_parts(capture.acts[is_harmful], capture.acts[~is_harmful], W).float().cuda()
    shift = capture.acts[is_harmful].double().mean(0) - capture.acts[~is_harmful].double().mean(0)
    target_rdo = rdo_target(direction, rdo_path)
    summary = {
        "model": model,
        "direction_norm": float(direction.norm()),
        "rdo_target_norm": float(target_rdo.norm()),
        "cosine_dim_rdo": float(target_rdo.norm() / direction.norm()),
    }
    tensors = {"direction": direction.float(), "rdo_target": target_rdo.float(), "shift": shift.float()}
    tensors |= blocks_tensors(capture.blocks)
    for name, target in (("greedy", direction), ("rdo", target_rdo)):
        run = greedy_set(parts, target.float().cuda(), STEPS)
        tensors[f"{name}/order"] = run.order.cpu()
        tensors[f"{name}/rebuilt"] = run.rebuilt.cpu()
        summary[name] = {f"rebuilt_at_{k}": float(run.rebuilt[k - 1]) for k in (10, 100, 1000, 3000)}
        print(name, summary[name], flush=True)
    tensors["random_seed0/order"] = torch.randperm(parts.shape[1], generator=torch.Generator().manual_seed(0))
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / "orders.safetensors"))
    (out / "order.yaml").write_text(yaml.safe_dump(values))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("ORDERS DONE", summary, flush=True)


if __name__ == "__main__":
    main()
