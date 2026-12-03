"""A direction at a resid_pre site, split into the writes of single units, and the sparsest set of units behind it.

1. Site: the residual stream at the input of layer L, at one post-instruction position.
2. Pool: every unit of the chosen writers in layers 0 to L - 1: MLP neurons (the input of `down_proj`) and attention
   writers (the input of `o_proj`), flattened into one index (`pool`).
3. The write of unit n on one prompt, as it reaches the site: `(a_n * f) * w'_n`.
   - a_n: the unit's value at the site's position.
   - f: the post-norm factor of the unit's block at that token; 1 without post-norms.
   - w'_n: its projection column, times the post-norm gain and the layer scalars up to L (`models.residual`).
   - Only the direct write at the site's position counts, not the paths through later attention or MLPs.
4. The part of unit n in the direction: `u_n = Δ_n w'_n`, with Δ_n the mean of `a_n * f` over the target prompts minus
   the mean over the other prompts. In the pre-norm layout this is the paper's `(μ_harmful - μ_harmless) w_n`.
5. Greedy order (`sparse.greedy_set`): add the unit with the largest gain `2 u.m - |u|^2`, m the part of r still
   missing. Random order: the whole pool shuffled, the control.
- The parts of the whole pool plus the embedding's write sum to r exactly. `tests/integration` checks this per model.
"""

from typing import NamedTuple

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn
from transformers import PreTrainedModel

from .batching import padded
from .config import Writer
from .datasets import Rendered
from .models import ModelAdapter, read_resid_pre, writer_projection
from .models.hooks import hooks, store_input
from .models.residual import decoder_layers, norm_factor, norm_gain, post_norm, scale_to_site
from .pool import Block, WriterKind, writer_of
from .sparse import greedy_set

Vector = Float[Tensor, " d_model"]
Parts = Float[Tensor, "d_model unit"]
Columns = Float[Tensor, "d_model unit"]
UnitValues = Float[Tensor, "prompt unit"]


class SiteCapture(NamedTuple):
    resid: Float[Tensor, "prompt d_model"]
    """The residual stream at the site, fp64."""
    acts: UnitValues
    """Each unit's raw value at the site's position: what poles and ablations read."""
    factors: UnitValues
    """The post-norm factor of each unit's block at that token; 1 without post-norms."""
    blocks: list[Block]

    @property
    def scaled_acts(self) -> UnitValues:
        """`a_n * f`: the coefficient of the unit's effective column in its write."""
        return self.acts * self.factors


def pool_blocks_keys(layer: int, writers: list[Writer]) -> list[tuple[WriterKind, int]]:
    return [(writer.kind, i) for i in range(layer) for writer in writers]


def factor_hook(store: dict, key: tuple, norm: nn.Module):
    return lambda _module, args: store.__setitem__(key, norm_factor(norm, args[0]).detach())


@torch.no_grad()
def capture_site(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    rendered: list[Rendered],
    layer: int,
    writers: list[Writer],
    position: int,
    pad_id: int,
    batch_size: int,
) -> SiteCapture:
    keys = pool_blocks_keys(layer, writers)
    acts_store: dict[tuple[WriterKind, int], Tensor] = {}
    factor_store: dict[tuple[WriterKind, int], Tensor] = {}
    handles = []
    for kind, i in keys:
        writer = writer_of(kind)
        handles.append(writer_projection(adapter, model, writer, i).register_forward_pre_hook(store_input(acts_store, (kind, i))))
        norm = post_norm(decoder_layers(model)[i], writer)
        if norm is not None:
            handles.append(norm.register_forward_pre_hook(factor_hook(factor_store, (kind, i), norm)))
    resid, acts, factors = [], [], []
    with hooks(handles):
        for start in range(0, len(rendered), batch_size):
            chunk = rendered[start : start + batch_size]
            ids, mask = padded([r.input_ids for r in chunk], pad_id)
            x = read_resid_pre(model, layer, ids.to(model.device), mask.to(model.device))
            for j, r in enumerate(chunk):
                p = r.positions[position]
                resid.append(x[j, p].double().cpu())
                acts.append(torch.cat([acts_store[key][j, p] for key in keys]).float().cpu())
                factors.append(torch.cat([block_factor(factor_store, acts_store, key, j, p) for key in keys]).cpu())
    blocks = [Block(kind, i, acts_store[(kind, i)].shape[-1]) for kind, i in keys]
    return SiteCapture(torch.stack(resid), torch.stack(acts), torch.stack(factors), blocks)


class PooledMeans(NamedTuple):
    """Per category: the mean over its examples of the mean over each example's read positions."""

    resid: Float[Tensor, "category d_model"]
    scaled_acts: Float[Tensor, "category unit"]
    acts: Float[Tensor, "category unit"]
    token_norm: float
    """The mean norm of the stream at the site over every read token, for steering strengths."""
    blocks: list[Block]


@torch.no_grad()
def capture_pooled(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    rendered: dict[str, list[Rendered]],
    layer: int,
    writers: list[Writer],
    pad_id: int,
    batch_size: int,
) -> PooledMeans:
    """`capture_site` for examples read at many positions (stories): each example's mean over its positions.

    - Per-example means are summed per category on the GPU, so nothing per example is kept.
    """
    keys = pool_blocks_keys(layer, writers)
    acts_store: dict[tuple[WriterKind, int], Tensor] = {}
    factor_store: dict[tuple[WriterKind, int], Tensor] = {}
    handles = []
    for kind, i in keys:
        writer = writer_of(kind)
        handles.append(writer_projection(adapter, model, writer, i).register_forward_pre_hook(store_input(acts_store, (kind, i))))
        norm = post_norm(decoder_layers(model)[i], writer)
        if norm is not None:
            handles.append(norm.register_forward_pre_hook(factor_hook(factor_store, (kind, i), norm)))
    categories = list(rendered)
    sums: dict[str, list[Tensor]] = {}
    norm_sum, norm_count = 0.0, 0
    with hooks(handles):
        for c in categories:
            for start in range(0, len(rendered[c]), batch_size):
                chunk = rendered[c][start : start + batch_size]
                ids, mask = padded([r.input_ids for r in chunk], pad_id)
                x = read_resid_pre(model, layer, ids.to(model.device), mask.to(model.device))
                for j, r in enumerate(chunk):
                    p = torch.tensor(r.positions, device=x.device)
                    raw = torch.cat([acts_store[key][j, p].float() for key in keys], -1)
                    factor = torch.cat([pooled_factor(factor_store, acts_store, key, j, p) for key in keys], -1)
                    row = [x[j, p].double().mean(0), (raw * factor).double().mean(0), raw.double().mean(0)]
                    sums[c] = row if c not in sums else [a + b for a, b in zip(sums[c], row)]
                    norm_sum += float(x[j, p].float().norm(dim=-1).sum())
                    norm_count += len(r.positions)
    means = [[t.cpu() / len(rendered[c]) for t in sums[c]] for c in categories]
    blocks = [Block(kind, i, acts_store[(kind, i)].shape[-1]) for kind, i in keys]
    return PooledMeans(
        resid=torch.stack([m[0] for m in means]),
        scaled_acts=torch.stack([m[1] for m in means]),
        acts=torch.stack([m[2] for m in means]),
        token_norm=norm_sum / norm_count,
        blocks=blocks,
    )


def pooled_factor(factor_store: dict, acts_store: dict, key: tuple, row: int, positions: Tensor) -> Float[Tensor, "pos unit"]:
    width = acts_store[key].shape[-1]
    if key not in factor_store:
        return torch.ones(len(positions), width, device=positions.device)
    return factor_store[key][row, positions].float()[:, None].expand(-1, width)


def block_factor(factor_store: dict, acts_store: dict, key: tuple, row: int, position: int) -> Float[Tensor, " unit"]:
    """The block's factor repeated over its units, so it lines up with the flat unit index."""
    width = acts_store[key].shape[-1]
    if key not in factor_store:
        return torch.ones(width)
    return factor_store[key][row, position].float().expand(width)


def effective_columns(model: PreTrainedModel, adapter: ModelAdapter, blocks: list[Block], site_layer: int) -> Columns:
    """`w'_n` of every pool unit: the projection column, times the post-norm gain and the layer scalars up to the site."""
    columns = []
    for b in blocks:
        writer = writer_of(b.writer)
        W = writer_projection(adapter, model, writer, b.layer).weight.float().cpu()
        gain = norm_gain(post_norm(decoder_layers(model)[b.layer], writer), W.shape[0])
        columns.append(scale_to_site(model, b.layer, site_layer) * gain[:, None] * W)
    return torch.cat(columns, dim=1)


def unit_shifts(target: UnitValues, other: UnitValues) -> Float[Tensor, " unit"]:
    """Δ_n: the mean of `a_n * f` over the target prompts minus the mean over the other prompts, fp64."""
    return target.double().mean(0) - other.double().mean(0)


def unit_parts(shifts: Float[Tensor, " unit"], columns: Columns) -> Parts:
    return columns.double() * shifts[None, :]


def summed_direction(shifts: Float[Tensor, " unit"], columns: Columns, units: Int[Tensor, " k"]) -> Vector:
    """The sum of the parts of `units`: the direction a set of units writes."""
    return columns[:, units].double() @ shifts[units].double()


def greedy_order(parts: Parts, direction: Vector, max_steps: int):
    return greedy_set(parts.float(), direction.float().to(parts.device), max_steps)


def random_order(n_units: int, seed: int) -> Int[Tensor, " unit"]:
    return torch.randperm(n_units, generator=torch.Generator().manual_seed(seed))


def rebuilt_share(direction: Vector, removed: Vector) -> float:
    missing = direction - removed
    return 1 - float(missing @ missing) / float(direction @ direction)
