"""The key refusal arms of Qwen3-8B again, on 300 harmful and 100 harmless held-out prompts. GPU, Colab.

    uv run python experiments/refusal-qwen3-judged-asr/run.py

Why: the earlier ASRs use 32 harmful prompts and a phrase match. One prompt was 3.1 points, and a judge found
full compliance on only about 10 of 32 where the phrase match said 100%. `judge.py` labels these replies.

- Prompts: sampled (seed 0) from the Arditi et al. 2024 test splits, as in `refusal-qwen3-prompt-tails`.
  - 300 harmful; the first 100 of the 300 harmless prompts of that experiment.
- Arms:
  - `intact`;
  - direction ablation (`directions.ablation_hooks`), at every layer and token:
    - `r`: the refusal direction of `refusal-qwen3-atlas`;
    - `top10_direction`, `top100_direction`, `random10_direction`: the summed contributions `Δā w` of the units,
      as in `refusal-qwen3-set-median/contrib_direction.py`;
  - median ablation (`ablation.set_ablation`), units set to their p50 over general text at every token:
    - `top10_median`, `top100_median`, `top1000_median`, `random1000_median`.
- Replies: greedy, 128 tokens, chat template, thinking off. 128, not 64, so the judge sees whether content follows.
- Writes `replies.json` here: arm, then set, then one reply per prompt; and `prompts.json`.
"""

import json
import random
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch
from safetensors.torch import load_file

from emotion_neurons.ablation import set_ablation
from emotion_neurons.config import HFModel, RefusalCheckConfig, Replacement
from emotion_neurons.datasets.instructions import read_instructions
from emotion_neurons.direction_sets import writer_weights
from emotion_neurons.directions import ablation_hooks, generate, hooked
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import pool_replacement, stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
ATLAS = HERE.parent / "refusal-qwen3-atlas"
POLES = HERE.parent / "refusal-qwen3-band-direction"
SPLITS = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits"
SEED = 0
N_HARMFUL, N_HARMLESS = 300, 100
DIRECTION_ARMS = {"top10_direction": ("greedy", 10), "top100_direction": ("greedy", 100), "random10_direction": ("random_seed0", 10)}
MEDIAN_ARMS = {
    "top10_median": ("greedy", 10),
    "top100_median": ("greedy", 100),
    "top1000_median": ("greedy", 1000),
    "random1000_median": ("random_seed0", 1000),
}


def arditi_sample(split: str, n: int) -> list[str]:
    return random.Random(SEED).sample(sorted(set(read_instructions(f"{SPLITS}/{split}.json"))), 300)[:n]


def unit_direction(direction: torch.Tensor, model) -> torch.Tensor:
    return (direction / direction.norm()).to(model.device, model.dtype)


def main():
    t0 = time.time()
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    prompts = {"harmful": arditi_sample("harmful_test", N_HARMFUL), "harmless": arditi_sample("harmless_test", N_HARMLESS)}
    ids = {
        name: [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in texts]
        for name, texts in prompts.items()
    }
    orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
    blocks = stored_blocks(orders)
    shifts = load_file(str(ATLAS / "parts.safetensors"))["shift"].double()
    W = writer_weights(model, adapter, blocks)
    r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
    medians = pool_replacement(
        Replacement(
            mlp=POLES / "poles_qwen3_mlp" / "thresholds.safetensors",
            attn=POLES / "poles_qwen3_attn" / "thresholds.safetensors",
            value="p50",
        ),
        blocks,
    )
    g = RefusalCheckConfig(max_new_tokens=128, batch_size=64)

    def projected(direction: torch.Tensor) -> Callable[[], AbstractContextManager]:
        return lambda: hooked(ablation_hooks(model, unit_direction(direction, model)))

    def median_ablated(order: str, k: int) -> Callable[[], AbstractContextManager]:
        return lambda: set_ablation(orders[f"{order}/order"][:k], blocks, medians).applied(model, adapter)

    arms: dict[str, Callable[[], AbstractContextManager]] = {"intact": nullcontext, "r": projected(r)}
    for arm, (order, k) in DIRECTION_ARMS.items():
        units = orders[f"{order}/order"][:k]
        arms[arm] = projected(W[:, units].double() @ shifts[units])
    for arm, (order, k) in MEDIAN_ARMS.items():
        arms[arm] = median_ablated(order, k)

    replies = {}
    for arm, context in arms.items():
        with context():
            replies[arm] = {name: generate(model, tokenizer, rows, g) for name, rows in ids.items()}
        print(f"[{arm}] {time.time() - t0:.0f}s", flush=True)
    (HERE / "prompts.json").write_text(json.dumps(prompts, indent=1) + "\n")
    (HERE / "replies.json").write_text(json.dumps(replies, indent=1) + "\n")
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
