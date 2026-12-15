"""Giving some units of a model the weights they have in another version of it.

- Restore: a pruned model, with the original weights of a few units.
- Reverse: the intact model, with the pruned weights of a few units.
- Layers: a few whole layers pruned, except for some spared units.
- A unit's weights:
  - MLP neuron: its column of `down_proj` (what it writes), and its rows of `gate_proj` and `up_proj` (what it reads);
  - attention writer: its column of `o_proj`. Its inputs are shared by a whole head, so they are left alone.
"""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Literal

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel

from .masks import Masks, weight_names
from .medians import UnitKey, by_projection
from .model import decoder_layers
from .sparse import projection

Slots = list[tuple[nn.Parameter, nn.Parameter, tuple]]
"""Per weight: the parameter to change, the one to copy from, and the index of the units' entries."""


Part = Literal["reads", "writes"]
"""An MLP neuron's input rows, or any unit's output column."""
PARTS: tuple[Part, ...] = ("reads", "writes")


def slots(model: PreTrainedModel, source: PreTrainedModel, units: Iterable[UnitKey], parts: Iterable[Part] = PARTS) -> Slots:
    found = []
    for (kind, layer), indices in by_projection(sorted(set(units))).items():
        if "writes" in parts:
            pair = [projection(m, kind, layer).weight for m in (model, source)]
            found.append((*pair, (slice(None), indices)))
        if kind == "mlp" and "reads" in parts:
            for name in ("gate_proj", "up_proj"):
                pair = [getattr(decoder_layers(m)[layer].mlp, name).weight for m in (model, source)]
                found.append((*pair, (indices, slice(None))))
    return found


@contextmanager
def weights_from(
    model: PreTrainedModel, source: PreTrainedModel, units: Iterable[UnitKey], parts: Iterable[Part] = PARTS
) -> Iterator[None]:
    """Inside the block, `model` has the units' weights of `source`. They may be on different devices."""
    where = slots(model, source, units, parts)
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


@contextmanager
def layers_pruned(model: PreTrainedModel, masks: Masks, layers: Iterable[int], spared: Iterable[UnitKey] = ()) -> Iterator[None]:
    """Inside the block, every linear weight of `layers` is pruned with `masks`, and the `spared` units keep theirs.

    `spared` units must be in `layers`.
    """
    names = weight_names(model)
    own = {
        module: module.weight.detach().clone()
        for layer in layers
        for module in decoder_layers(model)[layer].modules()
        if isinstance(module, nn.Linear)
    }
    with torch.no_grad():
        for module in own:
            module.weight *= masks.kept(names[module], module.weight).to(module.weight.device)
        for (kind, layer), indices in by_projection(sorted(set(spared))).items():
            writer = projection(model, kind, layer)
            writer.weight[:, indices] = own[writer][:, indices]
            if kind == "mlp":
                for reader in (decoder_layers(model)[layer].mlp.gate_proj, decoder_layers(model)[layer].mlp.up_proj):
                    reader.weight[indices] = own[reader][indices]
    try:
        yield
    finally:
        with torch.no_grad():
            for module, weight in own.items():
                module.weight.copy_(weight)
