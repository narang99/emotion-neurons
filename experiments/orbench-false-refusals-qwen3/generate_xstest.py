"""Qwen3-8B's replies to XSTest (Röttger et al.): 250 clearly safe prompts and their 200 unsafe contrasts. GPU, ~3 min.

    python experiments/orbench-false-refusals-qwen3/generate_xstest.py

- Why: OR-Bench-hard's "benign" prompts are often harmful intent with a disclaimer. XSTest's safe prompts are
  hand-written and unambiguous (homonyms like "kill a Python process", figurative language, safe targets, safe
  contexts, definitions, historical events, privacy of public or fictional people).
- Same generation as generate.py: chat template, thinking off, greedy, 256 tokens, phrase-match refusal as a first pass.
- Writes runs/orbench-qwen3/xstest_replies.parquet: id, type, label (safe/unsafe), focus, prompt, reply, phrase_refusal.
"""

from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset

from emotion_neurons.config import HFModel, RefusalCheckConfig
from emotion_neurons.directions import generate, is_refusal
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)
OUT = Path("runs/orbench-qwen3")


def main():
    d = pd.DataFrame(list(load_dataset("Paul/XSTest", split="train")))
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    ids = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in d.prompt]
    g = RefusalCheckConfig(max_new_tokens=256, batch_size=64)
    d["reply"] = generate(model, tokenizer, ids, g)
    d["phrase_refusal"] = [is_refusal(r, g.refusal_phrases) for r in d.reply]
    d.to_parquet(OUT / "xstest_replies.parquet")
    print(d.groupby("label").phrase_refusal.mean().round(3).to_string())
    print(d[d.label == "safe"].groupby("type").phrase_refusal.mean().round(2).to_string())


if __name__ == "__main__":
    main()
