"""Removing a direction from the residual stream, and adding one.

- Removal projects the direction out of everything that writes into the residual stream: the token embeddings and
  every `o_proj` and `down_proj` output. So it never enters the stream at any layer or token (Arditi et al. 2024).
- `alpha` scales the removed component: 1 removes it, 2 also flips it.
- A direction is [d_model], or [batch, d_model] for one direction per example (defense training).
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch.nn.functional as F
from torch import Tensor, nn
from transformers import PreTrainedModel

from .model import decoder_layers


def residual_writers(model: PreTrainedModel) -> list[nn.Module]:
    writers = [model.get_input_embeddings()]
    for layer in decoder_layers(model):
        writers += [layer.self_attn.o_proj, layer.mlp.down_proj]
    return writers


def dot_product(x: Tensor, r: Tensor) -> Tensor:
    """x · r over the last axis. The axis is kept with size 1, so the result scales `r` per token."""
    return (x * r).sum(-1, keepdim=True)


@contextmanager
def removed(model: PreTrainedModel, direction: Tensor, alpha: float = 1.0) -> Iterator[None]:
    unit = F.normalize(direction.detach().float(), dim=-1)
    unit = unit if unit.dim() == 1 else unit[:, None, :]

    def project_out(_module, _args, output: Tensor) -> Tensor:
        r = unit.to(output.device)
        x = output.float()
        return (x - alpha * dot_product(x, r) * r).to(output.dtype)

    handles = [writer.register_forward_hook(project_out) for writer in residual_writers(model)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def added(model: PreTrainedModel, layer: int, vector: Tensor) -> Iterator[None]:
    """`vector` is added to the residual stream entering `layer`, at every token."""

    def add(_module, args, kwargs):
        if args:
            return (args[0] + vector.to(args[0]), *args[1:]), kwargs
        kwargs["hidden_states"] = kwargs["hidden_states"] + vector.to(kwargs["hidden_states"])
        return args, kwargs

    handle = decoder_layers(model)[layer].register_forward_pre_hook(add, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()
