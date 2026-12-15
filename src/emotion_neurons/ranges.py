"""Where units sit in their activation ranges, in one version of a model.

- A unit's range: its activations over WikiText-2 chunks, in this version of the model.
- Its harmful (harmless) mean: over prompts, at the site where r is read.
- Each mean is also given as a percentile of the range, and of the same unit's range in the intact model.
  - Both are needed. If pruning halves a unit's p99 and its harmful mean, its own percentile does not move.
"""

from typing import NamedTuple

import torch
from jaxtyping import Float
from torch import Tensor
from transformers import PreTrainedModel

from .medians import UnitKey
from .percentiles import Means, percentile
from .sparse import projection

TextActs = dict[UnitKey, Float[Tensor, " token"]]
QUANTILES = (0.001, 0.01, 0.5, 0.99, 0.999)


class Row(NamedTuple):
    state: str
    kind: str
    layer: int
    index: int
    p0_1: float
    p1: float
    p50: float
    p99: float
    p99_9: float
    harmful: float
    harmless: float
    harmful_percentile: float
    harmless_percentile: float
    harmful_intact_percentile: float
    along_r: float
    """The unit's output vector dotted with the intact model's r, as a unit vector. Times (harmful - harmless): its write along r."""


@torch.no_grad()
def rows_of(state: str, model: PreTrainedModel, text: TextActs, intact: TextActs, means: Means, r: Tensor) -> list[Row]:
    levels = torch.tensor(QUANTILES, dtype=torch.float64)
    unit_r = r.double().cpu() / r.double().cpu().norm()
    rows = []
    for (kind, layer, index), acts in text.items():
        harmful, harmless = (float(means[c][kind][layer, index]) for c in ("harmful", "harmless"))
        rows.append(
            Row(
                state,
                kind,
                layer,
                index,
                *acts.double().quantile(levels).tolist(),
                harmful,
                harmless,
                percentile(acts, harmful),
                percentile(acts, harmless),
                percentile(intact[kind, layer, index], harmful),
                float(projection(model, kind, layer).weight[:, index].double().cpu() @ unit_r),
            )
        )
    return rows
