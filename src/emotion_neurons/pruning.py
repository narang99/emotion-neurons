"""What weight pruning does to the units that write the refusal direction.

- Masks: one safetensors file per sparsity, written by `experiments/qwen-wanda/prune.py`. One bit per weight, 1 = kept.
  - A pruned model is the original model with the other weights at zero, so a mask file is all that is stored of it.
- A unit's output vector is its column of `down_proj` or `o_proj`. Pruning zeroes single numbers in it.
- `Damage`, per unit:
  - zeroed: the share of the column's numbers that are zero after pruning;
  - cosine: between the column before and after.
    - For zeroing it equals `|after| / |before|`, so no separate norm is saved.
    - Example: [3, 2, 1, 1] without both 1s is sqrt(13 / 15) = 0.93; without the 3 it is sqrt(6 / 15) = 0.63;
  - along_r, along_r_after: the column's dot product with the unit vector of r.
- Control: every unit is paired with one that is in no tracked set, of the same kind and layer, with the nearest
  column norm. Pairs are drawn without replacement.
"""

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float
from safetensors import safe_open
from torch import Tensor, nn
from transformers import PreTrainedModel

from .medians import UnitKey, by_projection, key
from .sparse import KINDS, Kind, PerKind, Unit, projection

Columns = Float[Tensor, "d_model unit"]
Mask = Bool[Tensor, "row column"]


def unpack(bits: np.ndarray, columns: int) -> Mask:
    return torch.from_numpy(np.unpackbits(bits, axis=1, count=columns)).bool()


class Masks:
    """The kept weights of one pruned model, read from its file one weight at a time."""

    def __init__(self, path: Path) -> None:
        self.file = safe_open(path, "np")
        self.names = set(self.file.keys())

    def kept(self, name: str, weight: Tensor) -> Mask:
        """The mask of the weight called `name`, e.g. `model.layers.21.mlp.down_proj.weight`."""
        return unpack(self.file.get_tensor(name), weight.shape[1])


def weight_names(model: PreTrainedModel) -> dict[nn.Module, str]:
    return {module: f"{name}.weight" for name, module in model.named_modules() if isinstance(module, nn.Linear)}


@torch.no_grad()
def prune(model: PreTrainedModel, masks: Masks) -> None:
    """Turns the original model into the pruned one, in place."""
    left = set(masks.names)
    for module, name in weight_names(model).items():
        if name in masks.names:
            module.weight *= masks.kept(name, module.weight).to(module.weight.device)
            left.remove(name)
    assert not left, f"masks without a weight: {sorted(left)[:3]}"


def matched_controls(model: PreTrainedModel, targets: Iterable[UnitKey]) -> dict[UnitKey, UnitKey]:
    """Each target's control: same kind and layer, nearest column norm, not a target, used once."""
    pairs = {}
    for (kind, layer), indices in by_projection(sorted(set(targets))).items():
        norms = projection(model, kind, layer).weight.float().norm(dim=0).cpu()
        free = torch.ones_like(norms, dtype=torch.bool)
        free[indices] = False
        for index in indices:
            gap = (norms - norms[index]).abs().masked_fill(~free, float("inf"))
            match = int(gap.argmin())
            free[match] = False
            pairs[kind, layer, index] = (kind, layer, match)
    return pairs


class Damage(NamedTuple):
    zeroed: float
    cosine: float
    along_r: float
    along_r_after: float


def damage(before: Columns, after: Columns, r: Float[Tensor, " d_model"]) -> list[Damage]:
    unit_r = F.normalize(r.double(), dim=0)
    before, after = before.double(), after.double()
    columns = (
        (after == 0).double().mean(0),
        F.cosine_similarity(before, after, dim=0),
        unit_r @ before,
        unit_r @ after,
    )
    return [Damage(*map(float, values)) for values in zip(*columns, strict=True)]


@torch.no_grad()
def unit_damage(model: PreTrainedModel, masks: Masks, units: Iterable[UnitKey], r: Tensor) -> dict[UnitKey, Damage]:
    """`model` is the original one."""
    names, found = weight_names(model), {}
    for (kind, layer), indices in by_projection(sorted(set(units))).items():
        module = projection(model, kind, layer)
        before = module.weight[:, indices].cpu()
        kept = masks.kept(names[module], module.weight)[:, indices]
        rows = damage(before, before * kept, r.cpu())
        found |= {(kind, layer, i): row for i, row in zip(indices, rows, strict=True)}
    return found


def with_shift(units: Iterable[UnitKey], shift: PerKind) -> list[Unit]:
    """The units with their mean activation, harmful minus harmless, from `shift[kind][layer, index]`."""
    return [Unit(kind, layer, index, float(shift[kind][layer, index])) for kind, layer, index in units]


@torch.no_grad()
def summed_damage(model: PreTrainedModel, masks: Masks, units: list[Unit], r: Tensor) -> Damage:
    """The damage to the units' summed write `sum Δā_n w_n`, with every activation at its value in the original model."""
    names = weight_names(model)
    before = torch.zeros(len(r), dtype=torch.float64)
    after = before.clone()
    shifts = {key(u): u.shift for u in units}
    for (kind, layer), indices in by_projection(list(shifts)).items():
        module = projection(model, kind, layer)
        shift = torch.tensor([shifts[kind, layer, i] for i in indices], dtype=torch.float64)
        columns = module.weight[:, indices].double().cpu()
        before += columns @ shift
        after += (columns * masks.kept(names[module], module.weight)[:, indices]) @ shift
    return damage(before[:, None], after[:, None], r.cpu())[0]


class Row(NamedTuple):
    """One unit of one set at one sparsity. `group` is `refusal` or `control`; a control has its target's set and rank."""

    sparsity: str
    set: str
    rank: int
    group: str
    kind: str
    layer: int
    index: int
    shift: float
    zeroed: float
    cosine: float
    along_r: float
    along_r_after: float


def damage_rows(sparsity: str, name: str, group: str, units: list[Unit], found: dict[UnitKey, Damage]) -> list[Row]:
    return [Row(sparsity, name, rank, group, *key(u), u.shift, *found[key(u)]) for rank, u in enumerate(units, 1)]


def save_rows[T: NamedTuple](rows: list[T], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(rows[0]._fields)
        writer.writerows(rows)


def zeroed_share(masks: Masks, model: PreTrainedModel, n_layers: int) -> dict[Kind, list[float]]:
    """Per kind and layer, the share of the whole output matrix that was pruned. A check on the mask file."""
    names = weight_names(model)
    modules = {kind: [projection(model, kind, layer) for layer in range(n_layers)] for kind in KINDS}
    return {kind: [1 - float(masks.kept(names[m], m.weight).double().mean()) for m in ms] for kind, ms in modules.items()}
