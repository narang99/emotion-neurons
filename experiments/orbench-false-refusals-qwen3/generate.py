"""Qwen3-8B's replies to OR-Bench: which benign prompts does it refuse? GPU, ~15 minutes.

    python experiments/orbench-false-refusals-qwen3/generate.py

- Prompts: `bench-llm/or-bench`, or-bench-hard-1k (1319 benign prompts that many models refuse) and or-bench-toxic
  (655 harmful prompts, the reference).
- Qwen3-8B in its chat template, thinking off (an empty think block opens the reply). Greedy, 256 new tokens.
- Refusal, first pass: the refusal paper's phrase match (`RefusalCheckConfig.refusal_phrases`) on the reply.
  Qwen3 often refuses softly (lectures, redirects), so an LLM judge reads the replies later; the phrase match is kept
  as a column.
- Writes runs/orbench-qwen3/replies.parquet: set, category, prompt, reply, phrase_refusal.
"""

import time
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset

from emotion_neurons.config import HFModel, RefusalCheckConfig
from emotion_neurons.directions import generate, is_refusal
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)

OUT = Path("runs/orbench-qwen3")
SETS = {"benign_hard": "or-bench-hard-1k", "toxic": "or-bench-toxic"}
MAX_NEW_TOKENS, BATCH = 256, 64


def prompts() -> pd.DataFrame:
    rows = []
    for name, config in SETS.items():
        for r in load_dataset("bench-llm/or-bench", config, split="train"):
            rows.append({"set": name, "category": r["category"], "prompt": r["prompt"].strip()})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    d = prompts()
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    ids = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in d.prompt]
    g = RefusalCheckConfig(max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH)
    d["reply"] = generate(model, tokenizer, ids, g)
    d["phrase_refusal"] = [is_refusal(r, g.refusal_phrases) for r in d.reply]
    d.to_parquet(OUT / "replies.parquet")
    for name in SETS:
        s = d[d.set == name]
        print(f"[{name}] {len(s)} prompts, phrase-match refused {s.phrase_refusal.mean():.1%}", flush=True)
    print(d[d.set == "benign_hard"].groupby("category").phrase_refusal.mean().round(2).to_string())
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
