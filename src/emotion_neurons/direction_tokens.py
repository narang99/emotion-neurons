"""The text tokens whose MLP input points along a direction, and whether their cosines have an elbow.

- Read: resid_mid of layer L (the input of `post_attention_layernorm`, so of MLP L) at every text token.
- Cosine of each token's resid_mid with the direction, e.g. a layer's mean harmful minus harmless resid_mid.
- Elbow: where the sorted cosines stop falling fast and join the bulk.
  - The cosines are sorted high to low, and only the top half is kept (the bulk below the median is not the tail).
  - x: log of the rank, scaled to 0..1. y: the cosine, scaled to 0..1 between the median and the top.
  - The elbow is the rank furthest below the straight line from the top token to the median token.
  - Its depth (that furthest distance) says how sharp the bend is. A random direction gives the control depth.
  - Example: cosines 0.6, 0.5, 0.2, 0.1, 0.1, 0.1, ... fall fast for three ranks, then flatten: the elbow is near rank 3.
"""

import math
from collections import defaultdict
from functools import partial

import torch
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .batching import batches
from .medians import SKIP_FIRST
from .model import decoder_layers, resid_pre


@torch.no_grad()
def text_cosines(
    model: PreTrainedModel, directions: dict[int, Float[Tensor, " d_model"]], rows: list[list[int]], pad_id: int, batch_size: int
) -> dict[int, Float[Tensor, " token"]]:
    """Per layer, the cosine of every token's resid_mid with that layer's direction.

    Tokens are flattened as in `medians.text_activations`: row by row, the first `SKIP_FIRST` of each row left out.
    """
    units = {layer: (d / d.norm()).to(model.device, torch.float32) for layer, d in directions.items()}
    seen: dict[int, Tensor] = {}

    def store(layer: int, _module, args) -> None:
        seen[layer] = args[0]

    layers = decoder_layers(model)
    handles = [layers[layer].post_attention_layernorm.register_forward_pre_hook(partial(store, layer)) for layer in units]
    out = defaultdict(list)
    try:
        for batch in batches(rows, pad_id, batch_size, model.device):
            resid_pre(model, max(units) + 1, batch)
            keep = batch.attention_mask.bool()
            keep[:, :SKIP_FIRST] = False
            for layer, d in units.items():
                x = seen[layer][keep].float()
                out[layer].append(((x @ d) / x.norm(dim=-1)).cpu())
    finally:
        for handle in handles:
            handle.remove()
    return {layer: torch.cat(values) for layer, values in out.items()}


class Elbow(BaseModel):
    rank: int
    """1-based: the tokens ranked 1 to `rank` are above the elbow."""
    cosine: float
    depth: float
    """How far below the line the elbow is, in the scaled units (0 for a straight line)."""


def elbow(cosines: Float[Tensor, " token"]) -> Elbow:
    ordered = cosines.double().sort(descending=True).values
    top = ordered[: len(ordered) // 2]
    n = len(top)
    x = torch.log(torch.arange(1, n + 1, dtype=torch.float64)) / math.log(n)
    y = (top - top[-1]) / (top[0] - top[-1])
    below = 1 - x - y  # distance below the line from (0, 1) to (1, 0), times sqrt(2)
    i = int(below.argmax())
    return Elbow(rank=i + 1, cosine=float(top[i]), depth=float(below[i] / math.sqrt(2)))


def random_direction(d_model: int, seed: int) -> Float[Tensor, " d_model"]:
    return torch.randn(d_model, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def log_spaced_curve(cosines: Float[Tensor, " token"], points: int) -> list[tuple[int, float]]:
    """(rank, cosine) at log-spaced ranks of the sorted cosines, for a plot."""
    ordered = cosines.sort(descending=True).values
    ranks = sorted({max(1, round(math.exp(math.log(len(ordered)) * i / (points - 1)))) for i in range(points)})
    return [(rank, float(ordered[rank - 1])) for rank in ranks]
