"""Giving some units of a model the weights they have in another version of it.

- Restore: a pruned model, with the original weights of a few units.
- Reverse: the intact model, with the pruned weights of a few units.
- A unit's weights:
  - MLP neuron: its column of `down_proj` (what it writes), and its rows of `gate_proj` and `up_proj` (what it reads);
  - attention writer: its column of `o_proj`. Its inputs are shared by a whole head, so they are left alone.
"""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel

from .medians import UnitKey, by_projection
from .model import decoder_layers
from .sparse import projection

Slots = list[tuple[nn.Parameter, nn.Parameter, tuple]]
"""Per weight: the parameter to change, the one to copy from, and the index of the units' entries."""


def slots(model: PreTrainedModel, source: PreTrainedModel, units: Iterable[UnitKey]) -> Slots:
    found = []
    for (kind, layer), indices in by_projection(sorted(set(units))).items():
        pair = [projection(m, kind, layer).weight for m in (model, source)]
        found.append((*pair, (slice(None), indices)))
        if kind == "mlp":
            for name in ("gate_proj", "up_proj"):
                pair = [getattr(decoder_layers(m)[layer].mlp, name).weight for m in (model, source)]
                found.append((*pair, (indices, slice(None))))
    return found


@contextmanager
def weights_from(model: PreTrainedModel, source: PreTrainedModel, units: Iterable[UnitKey]) -> Iterator[None]:
    """Inside the block, `model` has the units' weights of `source`. They may be on different devices."""
    where = slots(model, source, units)
    own: list[Tensor] = []
    with torch.no_grad():
        for target, other, index in where:
            own.append(target[index].clone())
            target[index] = other[index].to(target)
    try:
        yield
    finally:
        with torch.no_grad():
            for (target, _, index), values in zip(where, own, strict=True):
                target[index] = values
