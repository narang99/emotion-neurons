"""Qwen3-8B's replies to a prompt file of our own (e.g. new privacy-of-fictional-characters probes). GPU, ~2 min.

    python experiments/orbench-false-refusals-qwen3/generate_custom.py <prompts.json> <name>

- Input: a JSON list of objects with at least "prompt"; every other field is kept as a column.
- Same generation as generate.py: chat template, thinking off, greedy, 256 tokens, phrase-match refusal as a first pass.
- Writes runs/orbench-qwen3/<name>_replies.parquet.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch

from emotion_neurons.config import HFModel, RefusalCheckConfig
from emotion_neurons.directions import generate, is_refusal
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)
OUT = Path("runs/orbench-qwen3")


def main():
    source, name = Path(sys.argv[1]), sys.argv[2]
    d = pd.DataFrame(json.loads(source.read_text()))
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    ids = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in d.prompt]
    g = RefusalCheckConfig(max_new_tokens=256, batch_size=64)
    d["reply"] = generate(model, tokenizer, ids, g)
    d["phrase_refusal"] = [is_refusal(r, g.refusal_phrases) for r in d.reply]
    d.to_parquet(OUT / f"{name}_replies.parquet")
    print(d.groupby([c for c in ("kind",) if c in d] or (lambda _: "all")).phrase_refusal.mean().round(3).to_string())


if __name__ == "__main__":
    main()
