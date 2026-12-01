"""A model's replies to a prompt file of our own, and its neuron scan on those prompts. GPU.

    python experiments/stupid-refusals/custom.py --model google/gemma-4-12B-it --prompts <prompts.json> --name cyber_heldout

- Input: a JSON list of objects with at least "prompt"; other fields are kept.
- Replies as in generate.py (chat template, greedy, 192 tokens); neuron extremes over the prompt span as in scan.py.
- Writes runs/stupid-refusals/<model slug>/<name>_replies.parquet and <name>_scan.safetensors.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from generate import slug
from safetensors.torch import save_file
from scan import BATCH, SpanExtremes, prefix_length

from emotion_neurons.batching import padded
from emotion_neurons.config import HFModel, RefusalCheckConfig
from emotion_neurons.directions import generate
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    run = Path("runs/stupid-refusals") / slug(args.model)
    d = pd.DataFrame(json.loads(Path(args.prompts).read_text()))
    adapter = adapter_for(HFModel(name=args.model))
    model, tokenizer = adapter.load("cuda")
    rows = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in d.prompt]
    d["reply"] = generate(model, tokenizer, rows, RefusalCheckConfig(max_new_tokens=192, batch_size=64))
    d.to_parquet(run / f"{args.name}_replies.parquet")

    reader = SpanExtremes(model, adapter, adapter.n_layers(model))
    prefix = prefix_length(tokenizer, adapter)
    hi, lo = [], []
    for s in range(0, len(rows), BATCH):
        chunk = rows[s : s + BATCH]
        ids, mask = padded(chunk, tokenizer.pad_token_id)
        positions = torch.arange(ids.shape[1])[None, :]
        lengths = torch.tensor([len(r) for r in chunk])[:, None]
        reader.span = ((positions >= prefix) & (positions < lengths)).to(model.device)
        adapter.forward(model, ids.to(model.device), mask.to(model.device))
        h, l_ = reader.stacked()
        hi.append(h)
        lo.append(l_)
    save_file(
        {"span_max": torch.cat(hi).contiguous(), "span_min": torch.cat(lo).contiguous()},
        str(run / f"{args.name}_scan.safetensors"),
    )
    print(f"[{args.name}] {len(d)} prompts: replies and scan written", flush=True)


if __name__ == "__main__":
    main()
