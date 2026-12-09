"""Hydra compensation of the top refusal writers of Qwen3-8B, then the judged-ASR conditions. GPU, Colab.

    uv run python experiments/refusal-qwen3-hydra-compensation/run.py

Measure (`emotion_neurons.refusal_hydra`): clamp the top 10 units to their general-text median, read every unit's write
along r at layer 22's input, position -8, on 300 harmful and 100 harmless held-out prompts. Reply (`judge.py` labels):
six clamped sets, greedy, 128 tokens. A rerun skips what is saved.
"""

import json
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from emotion_neurons.config import HydraCompensationConfig
from emotion_neurons.hydra_compensation import Setup, condition_sets, measure, reply_all

HERE = Path(__file__).parent


def main():
    start = time.monotonic()

    def log(message: str):
        print(f"{time.monotonic() - start:.0f}s {message}", flush=True)

    cfg = HydraCompensationConfig.model_validate(yaml.safe_load((HERE / "config.yaml").read_text()))
    cfg.runs.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    setup = Setup(cfg)
    saved = cfg.runs / "compensating.safetensors"
    if not saved.exists():
        result, compensating = measure(setup, log)
        save_file({"compensating": compensating}, str(saved))
        (HERE / "compensation.json").write_text(json.dumps(result, indent=1) + "\n")
    compensating = load_file(str(saved))["compensating"]
    reply_all(setup, condition_sets(setup, compensating), cfg.runs, log)
    log("done")


if __name__ == "__main__":
    main()
