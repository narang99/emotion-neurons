"""A difference-of-means direction at one site, read from the model as it is or with an ablation applied.

- Site: the residual stream at one layer's input (resid_pre), at one post-instruction position.
- Direction: the target category's mean minus the other category's, over the train prompts (as in `directions`).
- With an ablation, the direction is recomputed in the ablated model (`paper_ablations`).
- Cosine floor: directions from two random halves of the train prompts, over several splits.
"""

import torch
import torch.nn.functional as F
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .ablation import MeanAblation, SetAblation, StackedAblation
from .batching import batches
from .datasets import Rendered
from .models import read_resid_pre
from .vectors import diff_of_means

Activations = Float[Tensor, "prompt d_model"]
Vector = Float[Tensor, " d_model"]


class SplitHalfFloor(BaseModel):
    cosines: list[float]
    mean: float
    min: float


@torch.no_grad()
def site_activations(
    model: PreTrainedModel,
    rendered: list[Rendered],
    layer: int,
    position: int,
    pad_id: int,
    batch_size: int,
    ablation: MeanAblation | StackedAblation | SetAblation | None = None,
) -> Activations:
    """resid_pre of `layer` at each prompt's post-instruction `position`, fp64 on the CPU. The pass stops there."""
    rows = []
    for batch in batches([r.input_ids for r in rendered], pad_id, batch_size, model.device):
        if ablation is not None:
            ablation.tokens = batch.attention_mask.bool()
        x = read_resid_pre(model, layer, batch.input_ids, batch.attention_mask)
        rows += [x[j, rendered[i].positions[position]].double().cpu() for j, i in enumerate(batch.index)]
    if ablation is not None:
        ablation.tokens = None
    return torch.stack(rows)


def direction(target: Activations, other: Activations) -> Vector:
    return diff_of_means(torch.stack([target.mean(0), other.mean(0)]), "rest")[0]


def cosine(a: Vector, b: Vector) -> float:
    return float(F.cosine_similarity(a, b, dim=0))


def split_half_floor(target: Activations, other: Activations, splits: int) -> SplitHalfFloor:
    """Cosine between the directions of two disjoint random halves of the prompts, per split."""
    cosines = []
    for seed in range(splits):
        g = torch.Generator().manual_seed(seed)
        t, o = torch.randperm(len(target), generator=g), torch.randperm(len(other), generator=g)
        a = direction(target[t[: len(t) // 2]], other[o[: len(o) // 2]])
        b = direction(target[t[len(t) // 2 :]], other[o[len(o) // 2 :]])
        cosines.append(cosine(a, b))
    return SplitHalfFloor(cosines=cosines, mean=sum(cosines) / len(cosines), min=min(cosines))


def site_vectors(acts: dict[str, Activations], target: str) -> dict[str, Vector]:
    """`<category>_mean` per category, and `direction`: the target's mean minus the other category's."""
    other = next(c for c in acts if c != target)
    return {f"{c}_mean": a.mean(0) for c, a in acts.items()} | {"direction": direction(acts[target], acts[other])}
