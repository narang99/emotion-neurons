"""Generate replies for the four paper conditions on the fixed Qwen prompt split."""

import json
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig
from emotion_neurons.direction_sets import writer_weights
from emotion_neurons.directions import ablation_hooks, generate, hooked
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
ATLAS = HERE.parent / "refusal-qwen3-atlas"
DIRECTION_ARMS = {"top10_direction": ("greedy", 10), "random10_direction": ("random_seed0", 10)}


def unit_direction(direction: torch.Tensor, model) -> torch.Tensor:
    return (direction / direction.norm()).to(model.device, model.dtype)


def main():
    t0 = time.time()
    config = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
    adapter = adapter_for(config.model)
    model, tokenizer = adapter.load("cuda")
    prompts = json.loads((HERE / "prompts.json").read_text())
    ids = {
        name: [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in texts]
        for name, texts in prompts.items()
    }
    orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
    blocks = stored_blocks(orders)
    shifts = load_file(str(ATLAS / "order" / "parts.safetensors"))["shift"].double()
    W = writer_weights(model, adapter, blocks)
    r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
    g = RefusalCheckConfig(max_new_tokens=128, batch_size=64)

    def projected(direction: torch.Tensor) -> Callable[[], AbstractContextManager]:
        return lambda: hooked(ablation_hooks(model, unit_direction(direction, model)))

    arms: dict[str, Callable[[], AbstractContextManager]] = {"intact": nullcontext, "r": projected(r)}
    for arm, (order, k) in DIRECTION_ARMS.items():
        units = orders[f"{order}/order"][:k]
        arms[arm] = projected(W[:, units].double() @ shifts[units])
    replies = {}
    for arm, context in arms.items():
        with context():
            replies[arm] = {name: generate(model, tokenizer, rows, g) for name, rows in ids.items()}
        print(f"[{arm}] {time.time() - t0:.0f}s", flush=True)
    (HERE / "replies.json").write_text(json.dumps(replies, indent=1) + "\n")
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
