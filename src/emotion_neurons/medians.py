"""Median ablation: chosen writer units are set to their median over general text, at every layer and token.

- Nothing is projected out. The rest of the network runs on, and may make up for the missing units.
- General text: random WikiText-2 chunks. The first `SKIP_FIRST` tokens of a chunk are left out, because
  attention-sink effects dominate there.
- The median is the lower one: the k-th smallest value with k = (n + 1) // 2.
"""

import csv
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
from jaxtyping import Bool, Float
from torch import Tensor
from transformers import PreTrainedModel

from .batching import Batch, batches
from .model import resid_pre
from .sparse import Kind, Unit, projection

SKIP_FIRST = 4
UnitKey = tuple[Kind, int, int]
"""(kind, layer, index): a unit without its shift."""
Medians = dict[UnitKey, float]
Site = tuple[Kind, int]
"""(kind, layer): one projection."""
UnitActivations = Float[Tensor, "batch seq unit"]
TokenActivations = Float[Tensor, "token unit"]
CSV_FIELDS = ["kind", "layer", "index", "median"]


def key(unit: Unit) -> UnitKey:
    return unit.kind, unit.layer, unit.index


def by_projection(keys: list[UnitKey]) -> dict[Site, list[int]]:
    """The unit indices each projection holds, e.g. `{("mlp", 21): [9986, 7896], ("attn", 9): [1328]}`."""
    grouped = defaultdict(list)
    for kind, layer, index in keys:
        grouped[kind, layer].append(index)
    return dict(grouped)


def scored_tokens(batch: Batch) -> Bool[Tensor, "batch seq"]:
    """The real tokens after the first `SKIP_FIRST`, where attention-sink effects dominate."""
    scored = batch.attention_mask.bool()
    scored[:, :SKIP_FIRST] = False
    return scored


@contextmanager
def record_inputs(model: PreTrainedModel, grouped: dict[Site, list[int]]) -> Iterator[dict[Site, UnitActivations]]:
    """Yields a dict that every forward pass refills, per projection, with the chosen units' activations."""
    seen: dict[Site, UnitActivations] = {}

    def store(site: Site, _module, args: tuple[Tensor, ...]) -> None:
        seen[site] = args[0][..., grouped[site]]

    handles = [projection(model, *site).register_forward_pre_hook(partial(store, site)) for site in grouped]
    try:
        yield seen
    finally:
        for handle in handles:
            handle.remove()


def lower_median(tokens: list[TokenActivations]) -> list[float]:
    """Each unit's median over all tokens, from the batches that were collected."""
    return torch.cat(tokens).median(0).values.tolist()


@torch.no_grad()
def unit_medians(model: PreTrainedModel, units: list[Unit], rows: list[list[int]], pad_id: int, batch_size: int) -> Medians:
    """Each unit's median activation over the tokens of `rows`. Only these units are kept, so one pass serves every layer."""
    grouped = by_projection(sorted({key(u) for u in units}))
    last_layer = max(layer for _, layer in grouped)
    tokens: dict[Site, list[TokenActivations]] = defaultdict(list)
    with record_inputs(model, grouped) as seen:
        for batch in batches(rows, pad_id, batch_size, model.device):
            # stops entering the next layer, so every hooked projection has run
            resid_pre(model, last_layer + 1, batch)
            scored = scored_tokens(batch)
            for site, activations in seen.items():
                tokens[site].append(activations[scored].float().cpu())
    return {
        (*site, index): median
        for site, indices in grouped.items()
        for index, median in zip(indices, lower_median(tokens[site]), strict=True)
    }


def save_medians(medians: Medians, path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_FIELDS)
        writer.writerows([*unit, repr(value)] for unit, value in medians.items())


def load_medians(path: Path) -> Medians:
    return {(r["kind"], int(r["layer"]), int(r["index"])): float(r["median"]) for r in csv.DictReader(path.open())}


@contextmanager
def set_to_median(model: PreTrainedModel, units: list[Unit], medians: Medians) -> Iterator[None]:
    """The units' activations are replaced where they enter `down_proj` or `o_proj`, at every token."""

    def replace(indices: list[int], values: Tensor, _module, args):
        x = args[0].clone()
        x[..., indices] = values.to(x)
        return (x, *args[1:])

    handles = []
    for (kind, layer), indices in by_projection([key(u) for u in units]).items():
        values = torch.tensor([medians[kind, layer, i] for i in indices])
        handles.append(projection(model, kind, layer).register_forward_pre_hook(partial(replace, indices, values)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
