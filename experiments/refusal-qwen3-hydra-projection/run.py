"""r' of the clamped Qwen3-8B, its reranked writers, and their summed contribution projected out of the intact model. GPU, Colab.

    uv run python experiments/refusal-qwen3-hydra-projection/run.py

Directions (`emotion_neurons.hydra_projection`): median-clamp the original top 10, fit r' at layer 22's input, position -8,
rerank the writers of layers 0 to 21 against r', and sum each set's output columns times its activation shifts.
Replies: every arm's unit direction is projected out of the intact model, greedy, 128 tokens, on the 300 + 100 held-out
prompts. `judge.py` labels them. A rerun skips saved replies.
"""

import json
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from emotion_neurons.config import HydraProjectionConfig
from emotion_neurons.hydra_compensation import Setup
from emotion_neurons.hydra_projection import measure_directions, reply_arms

HERE = Path(__file__).parent


def main():
    start = time.monotonic()

    def log(message: str):
        print(f"{time.monotonic() - start:.0f}s {message}", flush=True)

    cfg = HydraProjectionConfig.model_validate(yaml.safe_load((HERE / "config.yaml").read_text()))
    cfg.runs.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    setup = Setup(cfg)
    saved = cfg.runs / "vectors.safetensors"
    if not saved.exists():
        record, vectors = measure_directions(setup, cfg, log)
        save_file({name: v for name, v in vectors.items() if v is not None}, str(saved))
        (HERE / "directions.json").write_text(json.dumps(record, indent=1) + "\n")
    stored = load_file(str(saved))
    vectors = {"intact": None} | stored
    reply_arms(setup, vectors, cfg.runs, log)
    log("done")


if __name__ == "__main__":
    main()
