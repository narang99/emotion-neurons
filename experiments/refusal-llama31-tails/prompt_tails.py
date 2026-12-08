"""Per-prompt activations of the refusal units of Llama 3.1 on held-out prompts. GPU.

    python experiments/refusal-llama31-tails/prompt_tails.py

The port of `refusal-qwen3-prompt-tails/run.py`, for the Arditi et al. test splits only.

- Prompts: 300 harmful and 300 harmless, sampled (seed 0) from the Arditi et al. 2024 test splits, the Qwen3 sample.
  None of them built r or the greedy order.
- Read at the site of r (`order.yaml`): the 4,000 units of `units.safetensors`, same pool order, and the residual
  stream projected on the unit r, the baseline monitor.
- Writes here: `prompts.json` (set, text) and `prompt_acts.safetensors`.
"""

import json
import random
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from emotion_neurons.config import DirectionSetRunConfig
from emotion_neurons.datasets.base import Rendered
from emotion_neurons.datasets.instructions import post_instruction_length, read_instructions
from emotion_neurons.direction_sets import capture_site
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
SPLITS = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits"
N_ARDITI = 300
SEED = 0
BATCH = 32


def arditi_sample(split: str) -> list[str]:
    return random.Random(SEED).sample(sorted(set(read_instructions(f"{SPLITS}/{split}.json"))), N_ARDITI)


def render(text: str, tokenizer, adapter, post_length: int) -> Rendered:
    """As `InstructionSet.render`, so the position of r means the same token."""
    ids = tokenizer(adapter.chat_prompt(tokenizer, text), add_special_tokens=False)["input_ids"]
    return Rendered(input_ids=ids, positions=list(range(len(ids) - post_length, len(ids))))


def main():
    t0 = time.time()
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((HERE / "order.yaml").read_text()))
    orders = load_file(str(HERE / "order" / "orders.safetensors"))
    units = load_file(str(HERE / "units.safetensors"))
    r = orders["direction"].double()

    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    post_length = post_instruction_length(tokenizer, adapter) + cfg.data.instruction_positions
    sets = {"arditi_harmful": arditi_sample("harmful_test"), "arditi_harmless": arditi_sample("harmless_test")}
    rows = [(name, text) for name, texts in sets.items() for text in texts]
    rendered = [render(text, tokenizer, adapter, post_length) for _, text in rows]

    capture = capture_site(model, adapter, rendered, cfg.site, cfg.position, tokenizer.pad_token_id, BATCH)
    assert capture.blocks == stored_blocks(orders), "the capture's pool layout must match the order's"
    acts = capture.acts[:, units["units/flat"]].contiguous()
    r_projection = (capture.resid @ (r / r.norm())).float()
    save_file(
        {"acts": acts, "r_projection": r_projection, "units/flat": units["units/flat"]},
        str(HERE / "prompt_acts.safetensors"),
    )
    (HERE / "prompts.json").write_text(json.dumps([{"set": s, "text": t} for s, t in rows], indent=1) + "\n")
    print(f"[done] acts {tuple(acts.shape)} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
