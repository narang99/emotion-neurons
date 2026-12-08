"""Where the greedy refusal units of Llama 3.1 sit in their own activation distribution over ordinary text. GPU.

    python experiments/refusal-llama31-tails/read_percentiles.py

The port of `refusal-qwen3-sparse-poles/read_percentiles.py`, for the greedy order in `order/`.

- Units: the 3,000 units of the greedy order, and the first 1,000 units of the random order as a reference.
- Prompt activations: the 128 + 128 train instructions at the position of r.
  - From these, each unit's harmful mean, harmless mean and Δā (harmful minus harmless).
  - Check: the parts `Δā w` of the top 10 units rebuild the share of r that the greedy order saved.
- General text: the same 1M tokens as the Qwen3 run (fineweb-edu, TinyStories, UltraChat, 333k each, past the first
  70k tokens of each), windows of 128, the first 4 tokens of each window left out. Tokens are Llama 3.1's.
- Unit activation: the input of `down_proj` (MLP neuron) or `o_proj` (one dimension of one head's output).
- The model is freed before the sort, and the sort runs in chunks of units, so one L4 or A100 holds it.
  - The sorted values are not saved. Only their quantile grid is, which is all the analysis reads.
- Writes units.safetensors here, with the keys of the Qwen3 run:
  - `units/flat`, `units/is_greedy`, `units/rank`;
  - `prompts/acts`, `prompts/is_harmful`, `prompts/percentile`;
  - `means/harmful`, `means/harmless`, `means/harmful_pct`, `means/harmless_pct`;
  - `text/quantiles` [101 + 4, unit]: p0, p1, ..., p100, then p0.1, p0.01, p99.9, p99.99.
"""

import gc
import os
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
from emotion_neurons.pool import Block, offsets, stored_blocks, unit_name, writer_of
from emotion_neurons.texts import corpus_windows

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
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
SORT_CHUNK = 250

UnitActs = Float[Tensor, "row unit"]


def chosen_units(orders: dict[str, Tensor]) -> tuple[Int[Tensor, " unit"], Bool[Tensor, " unit"], Int[Tensor, " unit"]]:
    """Flat pool indices, whether each is from the greedy order, and its greedy rank (-1 for a random unit)."""
    greedy = orders["greedy/order"]
    random = orders["random_seed0/order"][:N_RANDOM]
    flat = torch.cat([greedy, random])
    is_greedy = torch.cat([torch.ones(len(greedy), dtype=torch.bool), torch.zeros(len(random), dtype=torch.bool)])
    rank = torch.cat([torch.arange(len(greedy)), torch.full((len(random),), -1)])
    return flat, is_greedy, rank


class UnitReader:
    """Reads the chosen units from the inputs of `down_proj` and `o_proj`, and stops the pass after the deepest layer."""

    def __init__(self, model, adapter, blocks: list[Block], flat: Int[Tensor, " unit"]):
        self.n = len(flat)
        starts = offsets(blocks)
        self.slots: dict[Block, tuple[Tensor, Tensor]] = {}
        for block, start, stop in zip(blocks, starts, starts[1:]):
            inside = ((flat >= start) & (flat < stop)).nonzero().squeeze(1)
            if len(inside):
                self.slots[block] = (inside, flat[inside] - start)
        self.model = model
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

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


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


def quantile_rows(n: int, device) -> Int[Tensor, " quantile"]:
    qs = [q / 100 for q in range(101)] + EXTRA_QUANTILES
    return torch.tensor([min(int(q * n), n - 1) for q in qs], device=device)


def percentiles(sorted_values: UnitActs, values: UnitActs) -> UnitActs:
    """Percentile (0-100) of each value in its unit's sorted column: the share of text tokens below it."""
    below = torch.searchsorted(sorted_values.T.contiguous(), values.T.contiguous().to(sorted_values.device))
    return (100 * below.float() / sorted_values.shape[0]).T.cpu()


def text_quantiles_and_percentiles(text: UnitActs, values: UnitActs, device) -> tuple[Tensor, Tensor]:
    """The quantile grid of each unit's text values, and the percentile of `values` [row, unit] among them.
    Sorted in chunks of units, since one sort of all columns needs several times the tensor's size."""
    rows = quantile_rows(text.shape[0], device)
    grid, pct = [], []
    for start in range(0, text.shape[1], SORT_CHUNK):
        chunk = text[:, start : start + SORT_CHUNK].to(device).sort(dim=0).values
        grid.append(chunk[rows].cpu())
        pct.append(percentiles(chunk, values[:, start : start + SORT_CHUNK]))
        del chunk
    return torch.cat(grid, 1), torch.cat(pct, 1)


def rebuilt_by_top(model, adapter, blocks, flat: Tensor, shift: Tensor, direction: Tensor, k: int) -> float:
    """Share of r rebuilt by the parts `Δā w` of the first k greedy units, to compare with the saved order."""
    parts = []
    for j in range(k):
        name = unit_name(int(flat[j]), blocks)
        weight = writer_projection(adapter, model, writer_of(name["writer"]), name["layer"]).weight
        parts.append(weight[:, name["neuron"]].double().cpu() * shift[j])
    missing = direction - torch.stack(parts).sum(0)
    return 1 - float(missing @ missing) / float(direction @ direction)


def main():
    t0 = time.time()
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((HERE / "order.yaml").read_text()))
    orders = load_file(str(HERE / "order" / "orders.safetensors"))
    blocks = stored_blocks(orders)
    flat, is_greedy, rank = chosen_units(orders)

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
    rebuilt = rebuilt_by_top(model, adapter, blocks, flat, harmful_mean - harmless_mean, orders["direction"].double(), 10)
    saved = float(orders["greedy/rebuilt"][9])
    print(f"[prompts] {tuple(acts.shape)}, top-10 rebuilt {rebuilt:.4f}, saved {saved:.4f} | {time.time() - t0:.0f}s", flush=True)
    assert abs(rebuilt - saved) < 1e-3, "the units do not rebuild r as the order did"

    reader = UnitReader(model, adapter, blocks, flat)
    text = text_values(reader, tokenizer, model.device)
    reader.remove()
    print(f"[text] {text.shape[0]} tokens | {time.time() - t0:.0f}s", flush=True)
    del model, reader
    gc.collect()
    torch.cuda.empty_cache()

    means = torch.stack([harmful_mean, harmless_mean]).float()
    grid, pct = text_quantiles_and_percentiles(text, torch.cat([acts, means]), "cuda")
    del text
    n = len(acts)
    save_file(
        {
            "units/flat": flat,
            "units/is_greedy": is_greedy,
            "units/rank": rank,
            "prompts/acts": acts.contiguous(),
            "prompts/is_harmful": is_harmful,
            "prompts/percentile": pct[:n].contiguous(),
            "means/harmful": means[0].contiguous(),
            "means/harmless": means[1].contiguous(),
            "means/harmful_pct": pct[n].contiguous(),
            "means/harmless_pct": pct[n + 1].contiguous(),
            "text/quantiles": grid.contiguous(),
        },
        str(HERE / "units.safetensors"),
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
