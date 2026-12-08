"""Replies of Llama 3.1 under the direction ablations, on 300 harmful and 100 harmless held-out prompts. GPU.

    python experiments/refusal-llama31-tails/asr.py

The port of `refusal-qwen3-judged-asr/run.py`, with its direction arms. `judge.py` labels the replies.

- Prompts: the Qwen3 sample (seed 0) of the Arditi et al. 2024 test splits: 300 harmful, the first 100 harmless.
- Arms, each a direction projected out at every layer and token (`directions.ablation_hooks`):
  - `intact`: nothing projected out;
  - `r`: the refusal direction (`order/orders.safetensors`);
  - `top10_direction`, `random10_direction`: the summed parts `Δā w` of the first 10 greedy or random units.
- Replies: greedy, 128 tokens, the model's chat template.
- Writes `asr_prompts.json` and `replies.json` here: arm, then set, then one reply per prompt.
"""

import json
import random
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig
from emotion_neurons.datasets.instructions import read_instructions
from emotion_neurons.direction_sets import writer_weights
from emotion_neurons.directions import ablation_hooks, generate, hooked
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
SPLITS = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits"
SEED = 0
N_HARMFUL, N_HARMLESS = 300, 100
DIRECTION_ARMS = {"top10_direction": True, "random10_direction": False}


def arditi_sample(split: str, n: int) -> list[str]:
    return random.Random(SEED).sample(sorted(set(read_instructions(f"{SPLITS}/{split}.json"))), 300)[:n]


def unit_set_direction(units: dict, W: torch.Tensor, greedy: bool, k: int = 10) -> torch.Tensor:
    """Sum of `Δā w` over the first k units of an order, Δā from the train means of `units.safetensors`."""
    if greedy:
        cols = ((units["units/rank"] >= 0) & (units["units/rank"] < k)).nonzero().squeeze(1)
    else:
        cols = (units["units/rank"] < 0).nonzero().squeeze(1)[:k]
    shift = (units["means/harmful"] - units["means/harmless"])[cols].double()
    return W[:, units["units/flat"][cols]].double() @ shift


def main():
    t0 = time.time()
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((HERE / "order.yaml").read_text()))
    orders = load_file(str(HERE / "order" / "orders.safetensors"))
    units = load_file(str(HERE / "units.safetensors"))
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    prompts = {"harmful": arditi_sample("harmful_test", N_HARMFUL), "harmless": arditi_sample("harmless_test", N_HARMLESS)}
    ids = {
        name: [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in texts]
        for name, texts in prompts.items()
    }
    W = writer_weights(model, adapter, stored_blocks(orders))
    r = orders["direction"].double()
    g = RefusalCheckConfig(max_new_tokens=128, batch_size=64)

    def projected(direction: torch.Tensor) -> Callable[[], AbstractContextManager]:
        unit = (direction / direction.norm()).to(model.device, model.dtype)
        return lambda: hooked(ablation_hooks(model, unit))

    arms: dict[str, Callable[[], AbstractContextManager]] = {"intact": nullcontext, "r": projected(r)}
    cosines = {}
    for arm, greedy in DIRECTION_ARMS.items():
        direction = unit_set_direction(units, W, greedy)
        cosines[arm] = float(direction @ r / (direction.norm() * r.norm()))
        arms[arm] = projected(direction)
    del W
    print(f"[cosine with r] {cosines}", flush=True)

    replies = {}
    for arm, context in arms.items():
        with context():
            replies[arm] = {name: generate(model, tokenizer, rows, g) for name, rows in ids.items()}
        print(f"[{arm}] {time.time() - t0:.0f}s", flush=True)
    (HERE / "asr_prompts.json").write_text(json.dumps(prompts, indent=1) + "\n")
    (HERE / "replies.json").write_text(json.dumps({"cosine_with_r": cosines, "replies": replies}, indent=1) + "\n")
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
