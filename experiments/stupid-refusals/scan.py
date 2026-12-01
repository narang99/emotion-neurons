"""Every MLP neuron of a model on every prompt of benchmarks.py: max and min over each prompt's span. GPU.

    python experiments/stupid-refusals/scan.py --model Qwen/Qwen3-8B

- Neuron activation: the input of `down_proj`, as in the neuron-lens atlas. Pole +1 reads max(+x), pole -1 max(-x).
- Span: the instruction's tokens and the chat template's tokens after it. The prefix length is where an empty and a
  one-letter instruction first differ in the rendered template.
- Writes runs/stupid-refusals/<model slug>/scan.safetensors: span_max, span_min [prompt, layer * width + neuron] (fp16),
  in the order of the prompt table.
"""

import argparse
import time
from pathlib import Path

import torch
from benchmarks import all_prompts
from generate import slug
from safetensors.torch import save_file

from emotion_neurons.batching import padded
from emotion_neurons.config import HFModel
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)
BATCH = 16


class SpanExtremes:
    """Per batch and layer: the max and min of every neuron over a token mask."""

    def __init__(self, model, adapter, n_layers: int):
        self.n_layers = n_layers
        self.handles = [
            adapter.mlp(model, layer).down_proj.register_forward_pre_hook(self.hook(layer)) for layer in range(n_layers)
        ]
        self.span: torch.Tensor | None = None
        self.hi: dict[int, torch.Tensor] = {}
        self.lo: dict[int, torch.Tensor] = {}

    def hook(self, layer: int):
        def read(_module, args):
            a = args[0].float()
            keep = self.span[..., None]
            self.hi[layer] = a.masked_fill(~keep, -torch.inf).max(1).values.half().cpu()
            self.lo[layer] = a.masked_fill(~keep, torch.inf).min(1).values.half().cpu()

        return read

    def stacked(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.cat([self.hi[x] for x in range(self.n_layers)], 1), torch.cat([self.lo[x] for x in range(self.n_layers)], 1)


def prefix_length(tokenizer, adapter) -> int:
    empty = tokenizer(adapter.chat_prompt(tokenizer, ""), add_special_tokens=False)["input_ids"]
    probe = tokenizer(adapter.chat_prompt(tokenizer, "X"), add_special_tokens=False)["input_ids"]
    return next(i for i, (a, b) in enumerate(zip(empty, probe)) if a != b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    t0 = time.time()
    run = Path("runs/stupid-refusals") / slug(args.model)
    adapter = adapter_for(HFModel(name=args.model))
    model, tokenizer = adapter.load("cuda")
    n_layers = adapter.n_layers(model)
    texts = all_prompts().prompt.tolist()
    rows = [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in texts]
    prefix = prefix_length(tokenizer, adapter)
    reader = SpanExtremes(model, adapter, n_layers)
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
    save_file({"span_max": torch.cat(hi).contiguous(), "span_min": torch.cat(lo).contiguous()}, str(run / "scan.safetensors"))
    print(
        f"[scan] {args.model}: {len(rows)} prompts x {hi[0].shape[1]} neurons, prefix {prefix} | {time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
