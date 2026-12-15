"""Weakening or strengthening single units: their activations times a factor, at every token."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial

import torch
from torch import Tensor
from transformers import PreTrainedModel

from .medians import UnitKey, by_projection
from .sparse import projection


@contextmanager
def scaled(model: PreTrainedModel, factors: dict[UnitKey, float]) -> Iterator[None]:
    """A factor of 0.7 lets the unit write 70% of what it would. 0 removes its write."""

    def multiply(indices: list[int], values: Tensor, _module, args):
        x = args[0].clone()
        x[..., indices] *= values.to(x)
        return (x, *args[1:])

    handles = []
    for (kind, layer), indices in by_projection(list(factors)).items():
        values = torch.tensor([factors[kind, layer, i] for i in indices])
        handles.append(projection(model, kind, layer).register_forward_pre_hook(partial(multiply, indices, values)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
