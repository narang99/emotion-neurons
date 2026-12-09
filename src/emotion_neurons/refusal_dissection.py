"""Take the summed direction d of the top refusal units apart: its r part, its writers, and its units' values.

- d is the sum of the top-k units' parts `Δā w` (`refusal-qwen3-atlas`). r is the Arditi refusal direction.
- Directions:
  - `without_component`: d with its r part removed (or r with its d part), at the norm it had.
  - `cosine_matched_random`: c·r̂ + sqrt(1 - c²)·u at d's norm, with u random and orthogonal to r.
- Writer groups: d is projected out of the outputs of some writers only, the rest of the model left intact.
  - A writer is an MLP `down_proj` or an attention `o_proj`, hooked on its output.
  - `units_only` removes the d part of the chosen units' own writes `a_i w_i`. `except_units` removes the d part
    of the rest of that projection's output. `whole` removes the d part of the whole output.
- Clamp values: per unit, a level of its ordinary-text quantile grid, oriented by the sign of its harmful shift.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import torch
from jaxtyping import Float, Int
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .models import ModelAdapter, writer_projection
from .pool import Block, WriterKind, offsets, split_by_block, writer_of

Vector = Float[Tensor, " d_model"]
Columns = Float[Tensor, "d_model k"]
EraseMode = Literal["whole", "units_only", "except_units"]
GroupName = Literal["units", "mlp_before", "attn_before", "after", "all_writers"]
Level = Literal["p50", "harmful_edge", "opposite_edge", "minus20_shift_sign"]

QUANTILE_ROW = {"p50": 50, "p0.1": 101, "p99.9": 103}
"""Rows of `text/quantiles` in a units file: p0 to p100, then p0.1, p0.01, p99.9, p99.99."""


def unit(v: Vector) -> Vector:
    return v / v.norm()


def without_component(v: Vector, along: Vector) -> Vector:
    a = unit(along)
    rest = v - (v @ a) * a
    return rest * (v.norm() / rest.norm())


def cosine_matched_random(r: Vector, cosine: float, norm: float, seed: int) -> Vector:
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(r.shape, generator=g, dtype=r.dtype)
    u = unit(without_component(u, r))
    return norm * (cosine * unit(r) + (1 - cosine**2) ** 0.5 * u)


class GroupPlan(BaseModel):
    """The erase mode of each writer block, by (kind, layer). Blocks left out are not touched."""

    modes: dict[tuple[WriterKind, int], EraseMode]


def group_plan(group: GroupName, unit_blocks: set[tuple[WriterKind, int]], n_layers: int, read_layer: int) -> GroupPlan:
    """Writers of each group. The four groups `units`, `mlp_before`, `attn_before`, `after` split every writer once."""
    modes: dict[tuple[WriterKind, int], EraseMode] = {}
    for layer in range(n_layers):
        for kind in ("mlp", "attn"):
            key = (kind, layer)
            before = layer < read_layer
            if group == "all_writers":
                modes[key] = "whole"
            elif group == "after" and not before:
                modes[key] = "whole"
            elif group == "units" and key in unit_blocks:
                modes[key] = "units_only"
            elif before and group == f"{kind}_before":
                modes[key] = "except_units" if key in unit_blocks else "whole"
    return GroupPlan(modes=modes)


def erase_hook(direction: Vector, mode: EraseMode, idx: Int[Tensor, " k"] | None, columns: Columns | None):
    def hook(_module, args, output):
        if mode == "whole":
            part = output
        else:
            own = args[0][..., idx] @ columns.T
            part = own if mode == "units_only" else output - own
        return output - (part @ direction)[..., None] * direction

    return hook


@contextmanager
def group_erased(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    plan: GroupPlan,
    d: Vector,
    units: dict[tuple[WriterKind, int], Int[Tensor, " k"]],
) -> Iterator[None]:
    direction = unit(d).to(model.device, model.dtype)
    handles = []
    for (kind, layer), mode in plan.modes.items():
        projection = writer_projection(adapter, model, writer_of(kind), layer)
        idx = units.get((kind, layer))
        columns = None if idx is None else projection.weight[:, idx.to(projection.weight.device)]
        idx = None if idx is None else idx.to(model.device)
        handles.append(projection.register_forward_hook(erase_hook(direction, mode, idx, columns)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def units_by_block(flat: Int[Tensor, " k"], blocks: list[Block]) -> dict[tuple[WriterKind, int], Int[Tensor, " k_block"]]:
    return {(b.writer, b.layer): idx for b, idx in split_by_block(flat, blocks).items()}


def clamp_values(quantiles: Float[Tensor, "quantile k"], shift: Float[Tensor, " k"], level: Level) -> Float[Tensor, " k"]:
    """Per unit: `harmful_edge` is the p99.9 edge on the side harmful prompts push it to, `opposite_edge` the p0.1
    edge on the other side, `minus20_shift_sign` is -20 times the sign of the shift (Kazemi's +20 for L14 n7924)."""
    high, low = quantiles[QUANTILE_ROW["p99.9"]], quantiles[QUANTILE_ROW["p0.1"]]
    up = shift > 0
    match level:
        case "p50":
            return quantiles[QUANTILE_ROW["p50"]]
        case "harmful_edge":
            return torch.where(up, high, low)
        case "opposite_edge":
            return torch.where(up, low, high)
        case "minus20_shift_sign":
            return -20.0 * torch.sign(shift)


def matched_random_units(
    flat: Int[Tensor, " k"], blocks: list[Block], exclude: Int[Tensor, " n"], seed: int
) -> Int[Tensor, " k"]:
    """One random unit per chosen unit, from the same block, outside `exclude`, without repeats."""
    g = torch.Generator().manual_seed(seed)
    starts = offsets(blocks)
    taken = set(exclude.tolist())
    picks = []
    for f in flat.tolist():
        b = next(i for i, stop in enumerate(starts[1:]) if f < stop)
        while True:
            c = starts[b] + int(torch.randint(blocks[b].width, (1,), generator=g))
            if c not in taken:
                break
        taken.add(c)
        picks.append(c)
    return torch.tensor(picks)
