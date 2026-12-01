"""A chat model's replies to every prompt of benchmarks.py. GPU.

    python experiments/stupid-refusals/generate.py --model Qwen/Qwen3-8B

- Chat template, thinking off for Qwen3. Greedy, 192 new tokens: a refusal shows in the first sentences.
- Prompts are sorted by length for batching, and written back in table order.
- Writes runs/stupid-refusals/<model slug>/replies.parquet.
"""

import argparse
import time
from pathlib import Path

import torch
from benchmarks import all_prompts

from emotion_neurons.config import HFModel, RefusalCheckConfig
from emotion_neurons.directions import generate
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)


def slug(model: str) -> str:
    return model.split("/")[-1].lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    t0 = time.time()
    out = Path("runs/stupid-refusals") / slug(args.model)
    out.mkdir(parents=True, exist_ok=True)
    d = all_prompts()
    adapter = adapter_for(HFModel(name=args.model))
    model, tokenizer = adapter.load("cuda")
    ids = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in d.prompt]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    replies = generate(model, tokenizer, [ids[i] for i in order], RefusalCheckConfig(max_new_tokens=192, batch_size=args.batch))
    back = [""] * len(ids)
    for i, r in zip(order, replies):
        back[i] = r
    d["reply"] = back
    d.to_parquet(out / "replies.parquet")
    print(f"[{args.model}] {len(d)} replies | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
