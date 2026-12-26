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
from jaxtyping import Float
from torch import Tensor
from transformers import PreTrainedModel

from .batching import batches
from .model import resid_pre
from .sparse import Kind, Unit, projection

SKIP_FIRST = 4
UnitKey = tuple[Kind, int, int]
"""(kind, layer, index): a unit without its shift."""
Medians = dict[UnitKey, float]
CSV_FIELDS = ["kind", "layer", "index", "median"]


def key(unit: Unit) -> UnitKey:
    return unit.kind, unit.layer, unit.index


def by_projection(keys: list[UnitKey]) -> dict[tuple[Kind, int], list[int]]:
    """The unit indices each projection holds, e.g. `{("mlp", 21): [9986, 7896], ("attn", 9): [1328]}`."""
    grouped = defaultdict(list)
    for kind, layer, index in keys:
        grouped[kind, layer].append(index)
    return dict(grouped)


@torch.no_grad()
def text_activations(
    model: PreTrainedModel, units: list[Unit], rows: list[list[int]], pad_id: int, batch_size: int, first: int = SKIP_FIRST
) -> dict[UnitKey, Float[Tensor, " token"]]:
    """Each unit's activation at every real token of `rows` from position `first` on, in flat row-major order.

    Only these units are kept, so one pass serves every layer.
    """
    grouped = by_projection(sorted({key(u) for u in units}))
    seen: dict[tuple[Kind, int], Float[Tensor, "batch seq unit"]] = {}

    def store(where: tuple[Kind, int], _module, args) -> None:
        seen[where] = args[0][..., grouped[where]]

    handles = [projection(model, *where).register_forward_pre_hook(partial(store, where)) for where in grouped]
    last_layer = max(layer for _, layer in grouped)
    acts = defaultdict(list)
    try:
        for batch in batches(rows, pad_id, batch_size, model.device):
            # stops entering the next layer, so every hooked projection has run
            resid_pre(model, last_layer + 1, batch)
            keep = batch.attention_mask.bool()
            keep[:, :first] = False
            for where, a in seen.items():
                acts[where].append(a[keep].float().cpu())
    finally:
        for handle in handles:
            handle.remove()
    return {
        (*where, index): column
        for where, indices in grouped.items()
        for index, column in zip(indices, torch.cat(acts[where]).T, strict=True)
    }


def unit_medians(model: PreTrainedModel, units: list[Unit], rows: list[list[int]], pad_id: int, batch_size: int) -> Medians:
    acts = text_activations(model, units, rows, pad_id, batch_size)
    return {unit: float(values.median()) for unit, values in acts.items()}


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
