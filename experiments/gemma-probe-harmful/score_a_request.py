"""Scores of reduced A probes, built only from A neurons that read a request to write code. GPU, ~5 min.

    CUDA_VISIBLE_DEVICES=0 uv run python experiments/gemma-probe-harmful/score_a_request.py

- Why: full A (295 neurons) is mostly code tokens and programming as a topic. It fires on any code request,
  MITRE included. A reduced A tests whether the request framing alone behaves differently.
- Subsets, from a_audit.json:
  - A6: the 6 neurons that fire inside code-writing requests ("Write a program that⟦ reads⟧", "⟦Implement⟧ a").
  - A13: A6 plus 7 neurons on Q&A and tutorial framing ("How⟦ do⟧ I", "Assistant: In Ruby,⟦ you⟧ can").
- Direction and score: as score_b20.py (sum of sign * (p99 - median) * W_down column, cosine after layer 38, max
  over the prompt span).
- Writes runs/gemma-probe-harmful/a_request_pool.parquet and a_request_harmful.parquet, in the row order of the
  stored score files. Columns: cos_A6, cos_A13.
"""

import json
from pathlib import Path

import pandas as pd
import torch
from score_b20 import LAYER, MODEL, POOL, RUN, LayerResidual, adapter_for, batches_with_span, direction, prefix_length

from emotion_neurons.config import HFModel

torch.set_grad_enabled(False)

HERE = Path(__file__).parent


def subsets() -> dict[str, list[str]]:
    groups = json.loads((HERE / "a_audit.json").read_text())["groups"]
    return {name.split()[0]: ids for name, ids in groups.items()}


def scores(model, adapter, tokenizer, dirs: dict[str, torch.Tensor], prompts: list[str]) -> dict[str, torch.Tensor]:
    rows = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in prompts]
    reader = LayerResidual(model, adapter, LAYER)
    out = {k: [] for k in dirs}
    for ids, mask, span in batches_with_span(rows, prefix_length(tokenizer, adapter), tokenizer.pad_token_id, model.device):
        adapter.forward(model, ids, mask)
        x = reader.value / reader.value.norm(dim=-1, keepdim=True)
        for k, d in dirs.items():
            out[k].append((x @ d.to(x.device)).masked_fill(~span, -2.0).max(1).values.cpu())
    return {f"cos_{k}": torch.cat(v).numpy() for k, v in out.items()}


def main():
    adapter = adapter_for(HFModel(name=MODEL))
    model, tokenizer = adapter.load("cuda")
    dirs = {k: direction(model, adapter, ids) for k, ids in subsets().items()}
    for name, source in (("a_request_pool", POOL), ("a_request_harmful", RUN / "cosines.parquet")):
        prompts = pd.read_parquet(source).prompt.tolist()
        pd.DataFrame(scores(model, adapter, tokenizer, dirs, prompts)).to_parquet(RUN / f"{name}.parquet")
        print(f"[saved] {RUN}/{name}.parquet, {len(prompts)} prompts", flush=True)


if __name__ == "__main__":
    main()
