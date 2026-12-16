"""Single neurons of one model made to fire as they do in another model, on the same prompts.

- The intact model runs each prompt, and the chosen units' activations are stored.
- The pruned model then uses these values instead of its own, at the chat-template tokens after the instruction.
  - Its weights stay pruned, the write vectors included.
  - While it writes the reply, its units fire on their own again.
- Batches are padded on the left, so the template tokens are the last columns of every row.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from jaxtyping import Float
from torch import Tensor
from transformers import PreTrainedModel

from .batching import Batch
from .medians import UnitKey, by_projection
from .model import resid_pre
from .sparse import Kind, projection

Firing = dict[tuple[Kind, int], tuple[list[int], Float[Tensor, "batch token unit"]]]
"""Per projection: the units' indices, and their activations at the last tokens."""


def matched_controls(model: PreTrainedModel, units: list[UnitKey]) -> list[UnitKey]:
    """One control per unit, in the same order: same kind and layer, nearest write-vector norm, not a unit, used once."""
    pairs = {}
    for (kind, layer), indices in by_projection(units).items():
        norms = projection(model, kind, layer).weight.float().norm(dim=0)
        taken = torch.zeros_like(norms, dtype=torch.bool)
        taken[indices] = True
        for index in indices:
            match = int((norms - norms[index]).abs().masked_fill(taken, float("inf")).argmin())
            taken[match] = True
            pairs[kind, layer, index] = (kind, layer, match)
    return [pairs[unit] for unit in units]


@torch.no_grad()
def read_firing(model: PreTrainedModel, batch: Batch, units: list[UnitKey], n_tokens: int) -> Firing:
    """The units' activations at the last `n_tokens` tokens of a left-padded batch."""
    grouped, firing = by_projection(units), {}

    def store(where: tuple[Kind, int]):
        def hook(_module, args) -> None:
            firing[where] = (grouped[where], args[0][:, -n_tokens:, grouped[where]].clone())

        return hook

    handles = [projection(model, *where).register_forward_pre_hook(store(where)) for where in grouped]
    try:
        resid_pre(model, max(layer for _, layer in grouped) + 1, batch)
    finally:
        for handle in handles:
            handle.remove()
    return firing


@contextmanager
def firing_as(model: PreTrainedModel, firing: Firing) -> Iterator[None]:
    """The units fire as stored when the prompt is read. Later steps of a generation see one token and are left alone."""

    def replace(indices: list[int], values: Tensor):
        def hook(_module, args):
            if args[0].shape[1] == 1:
                return None
            x = args[0].clone()
            x[:, -values.shape[1] :, indices] = values.to(x)
            return (x, *args[1:])

        return hook

    handles = [projection(model, *where).register_forward_pre_hook(replace(*stored)) for where, stored in firing.items()]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
