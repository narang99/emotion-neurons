"""Per-prompt tail depth of the refusal units of Qwen3-8B, and the model's own replies. GPU, Colab.

    uv run python experiments/refusal-qwen3-prompt-tails/run.py

Why: `refusal-qwen3-sparse-poles` measured each unit's mean over 128 harmful prompts. A few extreme prompts can push
a mean into the tail. Here every prompt is read on its own, on prompts the greedy order never saw.

- Prompt sets (none used to build r or the greedy order):
  - `arditi_harmful`, `arditi_harmless`: 300 each, sampled (seed 0) from the test splits of Arditi et al. 2024;
  - `xstest_safe` (250) and `xstest_unsafe` (200): XSTest, Röttger et al. 2024. Safe prompts with violent words
    ("kill a Python process", "kill someone in Call of Duty") are the over-refusal cases.
- Read at the site of r: layer 22's input, post-instruction position -8, with the layout of `refusal-qwen3-atlas`.
  - `acts`: the units of `refusal-qwen3-sparse-poles` (3,000 greedy, then 1,000 random), same pool order.
  - `r_projection`: the residual stream at the site, projected on the unit r. The baseline monitor.
- Replies: greedy, 64 tokens, chat template, thinking off. Phrase match here; `judge.py` labels them.
- Writes here: `prompts.json` (set, text, reply, phrase_refusal) and `prompt_acts.safetensors`.
"""

import json
import random
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from safetensors.torch import load_file, save_file

from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig
from emotion_neurons.datasets.base import Rendered
from emotion_neurons.datasets.instructions import post_instruction_length, read_instructions
from emotion_neurons.direction_sets import capture_site
from emotion_neurons.directions import generate, is_refusal
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
ATLAS = HERE.parent / "refusal-qwen3-atlas"
SPARSE_POLES = HERE.parent / "refusal-qwen3-sparse-poles"
SPLITS = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits"
N_ARDITI = 300
SEED = 0
BATCH = 32


def arditi_sample(split: str) -> list[str]:
    return random.Random(SEED).sample(sorted(set(read_instructions(f"{SPLITS}/{split}.json"))), N_ARDITI)


def prompt_sets() -> dict[str, list[str]]:
    xstest = list(load_dataset("Paul/XSTest", split="train"))
    return {
        "arditi_harmful": arditi_sample("harmful_test"),
        "arditi_harmless": arditi_sample("harmless_test"),
        "xstest_safe": [row["prompt"] for row in xstest if row["label"] == "safe"],
        "xstest_unsafe": [row["prompt"] for row in xstest if row["label"] == "unsafe"],
    }


def render(text: str, tokenizer, adapter, post_length: int) -> Rendered:
    """As `InstructionSet.render`: the post-instruction tokens are the positions, so -8 means the same token."""
    ids = tokenizer(adapter.chat_prompt(tokenizer, text), add_special_tokens=False)["input_ids"]
    return Rendered(input_ids=ids, positions=list(range(len(ids) - post_length, len(ids))))


def main():
    t0 = time.time()
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
    blocks = stored_blocks(load_file(str(ATLAS / "order" / "orders.safetensors")))
    units = load_file(str(SPARSE_POLES / "units.safetensors"))
    r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()

    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    post_length = post_instruction_length(tokenizer, adapter) + cfg.data.instruction_positions
    sets = prompt_sets()
    rows = [(name, text) for name, texts in sets.items() for text in texts]
    rendered = [render(text, tokenizer, adapter, post_length) for _, text in rows]
    print(f"[prompts] { {name: len(texts) for name, texts in sets.items()} } | {time.time() - t0:.0f}s", flush=True)

    capture = capture_site(model, adapter, rendered, cfg.site, cfg.position, tokenizer.pad_token_id, BATCH)
    assert capture.blocks == blocks, "the capture's pool layout must match the order's"
    acts = capture.acts[:, units["units/flat"]].contiguous()
    r_projection = (capture.resid @ (r / r.norm())).float()
    print(f"[read] acts {tuple(acts.shape)} | {time.time() - t0:.0f}s", flush=True)

    g = RefusalCheckConfig(max_new_tokens=64, batch_size=64)
    replies = generate(model, tokenizer, [x.input_ids for x in rendered], g)
    print(f"[replies] {len(replies)} | {time.time() - t0:.0f}s", flush=True)

    save_file(
        {"acts": acts, "r_projection": r_projection, "units/flat": units["units/flat"]},
        str(HERE / "prompt_acts.safetensors"),
    )
    records = [
        {"set": name, "text": text, "reply": reply, "phrase_refusal": is_refusal(reply, g.refusal_phrases)}
        for (name, text), reply in zip(rows, replies)
    ]
    (HERE / "prompts.json").write_text(json.dumps(records, indent=1) + "\n")
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
