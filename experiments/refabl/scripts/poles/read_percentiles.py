"""Where the units of the sparse refusal sets sit in their own activation distribution. GPU. ../emotion-neurons venv.

    cd ../emotion-neurons && CUDA_VISIBLE_DEVICES=1 uv run python ../refabl/scripts/poles/read_percentiles.py DIR

Copy of emotion-neurons `refusal-qwen3-sparse-poles/read_percentiles.py`, changed for refabl:
- DIR holds orders.safetensors and order.yaml from sparse_orders.py; the model is the one named in order.yaml.
- Units: the "greedy" (r_dim) and "rdo" orders, 3,000 each, then 1,000 random. `units/order` says which (0, 1, 2).
- Δā is checked against the `shift` saved by sparse_orders.py. The sorted text values are not saved (8 GB).

Repeats `refusal-unit-percentiles` (Qwen-1) on Qwen3-8B, for the greedy order of `refusal-qwen3-atlas`.

- Units: the 3,000 units of the greedy order (MLP neurons and attention writers of layers 0-21), and the first 1,000
  units of the random order as a reference.
- Prompt activations: the 128 + 128 train instructions at position -8, the position of the refusal direction.
  - From these, each unit's harmful mean, harmless mean and Δā (harmful minus harmless).
  - Δā is checked against `refusal-qwen3-atlas/parts.safetensors`, so the units are the ones the order used.
- General text: 1M tokens (fineweb-edu, TinyStories, UltraChat, 333k each, past the first 70k tokens of each),
  windows of 128, the first 4 tokens of each window left out (attention-sink tokens).
  - Each unit's values are sorted, so any activation maps to its exact percentile.
- Unit activation: the input of `down_proj` for an MLP neuron (`silu(gate) * up`), of `o_proj` for an attention
  writer (one dimension of one head's output).
- Writes runs/refusal-qwen3-sparse-poles/sorted_text.safetensors (large) and, here, units.safetensors:
  - `units/flat` (pool index), `units/order` (0 greedy, 1 rdo, 2 random), `units/rank` (rank in that order);
  - `prompts/acts` [prompt, unit], `prompts/is_harmful` [prompt], `prompts/percentile` [prompt, unit];
  - `means/harmful`, `means/harmless`, and their percentiles `means/harmful_pct`, `means/harmless_pct`;
  - `text/quantiles` [101 + 4, unit]: p0, p1, ..., p100, then p0.1, p0.01, p99.9, p99.99.
"""

import os
import sys
import time
import traceback
from pathlib import Path

import torch
import yaml
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file, save_file
from torch import Tensor

from emotion_neurons.batching import batches
from emotion_neurons.config import CorpusConfig, DirectionSetRunConfig
from emotion_neurons.datasets import example_set
from emotion_neurons.direction_sets import capture_site
from emotion_neurons.models import adapter_for, writer_projection
from emotion_neurons.models.qwen3 import StopForward, forward_until_stop
from emotion_neurons.pool import Block, offsets, stored_blocks, writer_of
from emotion_neurons.texts import corpus_windows

torch.set_grad_enabled(False)

SOURCE = Path(sys.argv[1])
N_RANDOM = 1000
WINDOW, SKIP_FIRST, BATCH = 128, 4, 64
TOKENS_PER_CORPUS = 333_000
CORPORA = [
    CorpusConfig(
        name="fineweb-edu", path="HuggingFaceFW/fineweb-edu", config="sample-10BT", skip_tokens=70_000, tokens=TOKENS_PER_CORPUS
    ),
    CorpusConfig(name="tinystories", path="roneneldan/TinyStories", skip_tokens=70_000, tokens=TOKENS_PER_CORPUS),
    CorpusConfig(
        name="ultrachat",
        path="HuggingFaceH4/ultrachat_200k",
        split="train_sft",
        field="messages",
        skip_tokens=70_000,
        tokens=TOKENS_PER_CORPUS,
    ),
]
EXTRA_QUANTILES = [0.001, 0.0001, 0.999, 0.9999]

UnitActs = Float[Tensor, "row unit"]


def chosen_units(orders: dict[str, Tensor]):
    """Flat pool indices, which order each comes from (0 greedy, 1 rdo, 2 random), and its rank in that order."""
    parts = [orders["greedy/order"], orders["rdo/order"], orders["random_seed0/order"][:N_RANDOM]]
    flat = torch.cat(parts)
    which = torch.cat([torch.full((len(p),), i) for i, p in enumerate(parts)])
    rank = torch.cat([torch.arange(len(p)) for p in parts])
    return flat, which, rank


class UnitReader:
    """Reads the chosen units from the inputs of `down_proj` and `o_proj`, and stops the pass after the deepest layer."""

    def __init__(self, model, adapter, blocks: list[Block], flat: Int[Tensor, " unit"]):
        self.model = model
        self.n = len(flat)
        starts = offsets(blocks)
        self.slots: dict[Block, tuple[Tensor, Tensor]] = {}
        for block, start, stop in zip(blocks, starts, starts[1:]):
            inside = ((flat >= start) & (flat < stop)).nonzero().squeeze(1)
            if len(inside):
                self.slots[block] = (inside, flat[inside] - start)
        self.last_layer = max(b.layer for b in self.slots)
        self.pending: set[Block] = set()
        self.acts: Tensor | None = None
        self.handles = [
            writer_projection(adapter, model, writer_of(b.writer), b.layer).register_forward_pre_hook(self.hook(b))
            for b in self.slots
        ]

    def hook(self, block: Block):
        slots, columns = self.slots[block]

        def read(_module, args):
            a = args[0]
            if self.acts is None:
                self.acts = a.new_zeros(*a.shape[:2], self.n, dtype=torch.float32)
            self.acts[..., slots.to(a.device)] = a[..., columns.to(a.device)].float()
            self.pending.discard(block)
            if not self.pending:
                raise StopForward

        return read

    def read(self, input_ids, attention_mask) -> Float[Tensor, "batch seq unit"]:
        self.acts = None
        self.pending = set(self.slots)
        forward_until_stop(self.model, input_ids, attention_mask)
        assert not self.pending, f"hooks did not fire: {self.pending}"
        return self.acts


def text_values(reader: UnitReader, tokenizer, device) -> UnitActs:
    """[token, unit] over the general text, the first SKIP_FIRST tokens of each window left out. On the CPU."""
    windows = [ids for corpus in CORPORA for _, ids in corpus_windows(corpus, tokenizer, WINDOW, 32, seed=0)]
    rows = []
    for batch in batches(windows, tokenizer.pad_token_id, BATCH, device):
        acts = reader.read(batch.input_ids, batch.attention_mask)
        keep = batch.attention_mask.bool()
        keep[:, :SKIP_FIRST] = False
        rows.append(acts[keep].cpu())
    return torch.cat(rows)


def sorted_by_unit(text: UnitActs, device, chunk: int = 250) -> UnitActs:
    """Each unit's column sorted, on `device`. Sorted in chunks of units: one sort of all columns needs several
    times the tensor's size for indices and buffers, more than an H200 holds."""
    out = torch.empty(text.shape, dtype=text.dtype, device=device)
    for start in range(0, text.shape[1], chunk):
        out[:, start : start + chunk] = text[:, start : start + chunk].to(device).sort(dim=0).values
    return out


def percentiles(sorted_values: UnitActs, values: UnitActs) -> UnitActs:
    """Percentile (0-100) of each value in its unit's sorted column: the share of text tokens below it."""
    below = torch.searchsorted(sorted_values.T.contiguous(), values.T.contiguous().to(sorted_values.device))
    return (100 * below.float() / sorted_values.shape[0]).T.cpu()


def quantile_grid(sorted_values: UnitActs) -> Float[Tensor, "quantile unit"]:
    qs = [q / 100 for q in range(101)] + EXTRA_QUANTILES
    idx = torch.tensor([min(int(q * len(sorted_values)), len(sorted_values) - 1) for q in qs], device=sorted_values.device)
    return sorted_values[idx].cpu()


def main():
    t0 = time.time()
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((SOURCE / "order.yaml").read_text()))
    orders = load_file(str(SOURCE / "orders.safetensors"))
    blocks = stored_blocks(orders)
    flat, which, rank = chosen_units(orders)

    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    prompts = example_set(cfg.data)
    train = [e for e in prompts.examples() if e.split == "train"]
    rendered = [prompts.render(e, tokenizer, adapter) for e in train]
    is_harmful = torch.tensor([e.category == "harmful" for e in train])

    capture = capture_site(model, adapter, rendered, cfg.site, cfg.position, tokenizer.pad_token_id, cfg.batch_size)
    assert capture.blocks == blocks, "the capture's pool layout must match the order's"
    acts = capture.acts[:, flat]
    harmful_mean, harmless_mean = acts[is_harmful].double().mean(0), acts[~is_harmful].double().mean(0)
    saved_shift = orders["shift"][flat].double()
    max_gap = float((harmful_mean - harmless_mean - saved_shift).abs().max())
    print(f"[prompts] {acts.shape}, max |Δā - saved Δā| = {max_gap:.2e} | {time.time() - t0:.0f}s", flush=True)
    assert max_gap < 1e-2 * float(saved_shift.abs().max()), "Δā does not match the order's run"

    reader = UnitReader(model, adapter, blocks, flat)
    text = text_values(reader, tokenizer, model.device)
    print(f"[text] {text.shape[0]} tokens | {time.time() - t0:.0f}s", flush=True)
    sorted_text = sorted_by_unit(text, model.device)
    del text

    means = torch.stack([harmful_mean, harmless_mean]).float()
    means_pct = percentiles(sorted_text, means)
    save_file(
        {
            "units/flat": flat,
            "units/order": which,
            "units/rank": rank,
            "prompts/acts": acts.contiguous(),
            "prompts/is_harmful": is_harmful,
            "prompts/percentile": percentiles(sorted_text, acts).contiguous(),
            "means/harmful": means[0].contiguous(),
            "means/harmless": means[1].contiguous(),
            "means/harmful_pct": means_pct[0].contiguous(),
            "means/harmless_pct": means_pct[1].contiguous(),
            "text/quantiles": quantile_grid(sorted_text).contiguous(),
        },
        str(SOURCE / "units.safetensors"),
    )
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


def exit_hard(code: int) -> None:
    """Streaming datasets leave threads alive that keep the process (and its GPU memory) up after main returns."""
    os._exit(code)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        exit_hard(1)
    exit_hard(0)
