"""Per layer: the KL when a random direction is projected out of that layer's input (`emotion_neurons.sensitivity`). GPU.

    python scripts/stream_sensitivity.py --config experiments/<name>/sensitivity.yaml

Writes `<result_dir>/sensitivity.json`.
"""

import json
import sys

import torch

from emotion_neurons.config import SensitivityRunConfig, load_run_config
from emotion_neurons.models import adapter_for
from emotion_neurons.sensitivity import StreamSensitivity

torch.set_grad_enabled(False)


def main():
    cfg = load_run_config(SensitivityRunConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    prompts = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in cfg.prompts]
    rows = StreamSensitivity(model, prompts, cfg.seed).all_layers()
    for r in rows:
        print(f"[layer {r.layer}] kl {r.kl:.4f}, stream norm {r.stream_norm:.3g}, removed up to {r.removed:.3g}", flush=True)
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    out = {"model": cfg.model.name, "seed": cfg.seed, "prompts": cfg.prompts, "layers": [r.model_dump() for r in rows]}
    (cfg.result_dir / "sensitivity.json").write_text(json.dumps(out, indent=1))
    print(f"[saved] {cfg.result_dir}/sensitivity.json")


if __name__ == "__main__":
    main()
