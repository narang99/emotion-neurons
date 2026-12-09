"""The Hydra effect for refusal: how much of a clamped writer set's direct write along r the other units win back.

McGrath et al. 2023: ablating a component makes later components compensate, so the total effect is smaller than the
direct effect.

- Read site: the residual stream at one layer's input, at one post-instruction position (`config.ResidPreSite`).
- r̂ is the unit refusal direction. A unit's write along r̂ at one prompt is its activation times `r̂ · w`.
  - w is its output column: W_down for an MLP neuron, W_O for an attention writer.
  - Only the direct write at the read position counts, as in `direction_sets`.
- A gap is the mean over harmful prompts minus the mean over harmless prompts, of any per-prompt value.
- The read residual is the embedding plus the writes of every unit before the site. The embedding at the read
  position is one token for all prompts, so the gaps of the writes add up to the gap of the residual projection.
- A clamp sets chosen units to a constant, so their own gap is 0. Then, with S the clamped set:
  - direct = the gap of S's intact writes along r̂;
  - total = the gap of the residual projection, intact minus clamped;
  - compensation = direct - total = the change in the gaps of all units outside S, clamped minus intact.
- A unit can only change if it runs after a clamped unit (`downstream_mask`).
- Intervals resample the harmful and the harmless prompts, each with replacement, the same draws for every number
  (`Resampler`). Units are listed by their point estimate, so their intervals are optimistic. `selection_check` ranks
  on one half of the prompts and reads the other half.
"""

from contextlib import nullcontext
from typing import NamedTuple

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor
from transformers import PreTrainedModel

from .ablation import SetAblation
from .batching import batches
from .config import ResidPreSite
from .datasets import Rendered
from .direction_sets import capture_site
from .models import ModelAdapter, read_resid_pre, writer_projection
from .pool import Block, offsets, split_by_block, unit_name, writer_of

Vector = Float[Tensor, " d_model"]
UnitValues = Float[Tensor, " unit"]
PromptUnits = Float[Tensor, "prompt unit"]
PerPrompt = Float[Tensor, " prompt"]
Labels = Bool[Tensor, " prompt"]
Flat = Int[Tensor, " k"]


class SiteRead(NamedTuple):
    resid_along: PerPrompt
    writes: PromptUnits | None
    """Every unit's write along r̂ at each prompt. None when only the residual was read."""


def unit_writes_along(model: PreTrainedModel, adapter: ModelAdapter, blocks: list[Block], along: Vector) -> UnitValues:
    """`r̂ · w` for every unit of the pool."""
    rows = []
    for block in blocks:
        weight = writer_projection(adapter, model, writer_of(block.writer), block.layer).weight
        rows.append((along.to(weight.device, torch.float32) @ weight.float()).cpu())
    return torch.cat(rows)


def read_positions(tokens: list[list[int]], position: int) -> list[int]:
    assert all(len(row) + position >= 0 for row in tokens)
    return [len(row) + position for row in tokens]


@torch.no_grad()
def read_site(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    tokens: list[list[int]],
    site: ResidPreSite,
    position: int,
    along: Vector,
    unit_writes: UnitValues,
    clamp: SetAblation | None,
    pad_id: int,
    batch_size: int,
) -> SiteRead:
    """The residual projection and every unit's write along r̂, at the read position, under the clamp."""
    rendered = [Rendered(input_ids=row, positions=[p]) for row, p in zip(tokens, read_positions(tokens, position))]
    with nullcontext() if clamp is None else clamp.applied(model, adapter):
        captured = capture_site(model, adapter, rendered, site, 0, pad_id, batch_size)
    writes = captured.acts.mul_(unit_writes)
    return SiteRead(resid_along=captured.resid @ along.double(), writes=writes)


@torch.no_grad()
def read_resid_along(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    tokens: list[list[int]],
    layer: int,
    position: int,
    along: Vector,
    clamp: SetAblation | None,
    pad_id: int,
    batch_size: int,
) -> PerPrompt:
    """Only the residual projection, for conditions whose unit writes are not needed."""
    places = read_positions(tokens, position)
    values = torch.zeros(len(tokens), dtype=torch.float64)
    with nullcontext() if clamp is None else clamp.applied(model, adapter):
        for batch in batches(tokens, pad_id, batch_size, model.device):
            resid = read_resid_pre(model, layer, batch.input_ids, batch.attention_mask)
            rows = torch.arange(len(batch.index), device=resid.device)
            at = resid[rows, torch.tensor([places[i] for i in batch.index], device=resid.device)]
            values[batch.index] = (at.double() @ along.to(resid.device).double()).cpu()
    return values


def downstream_mask(blocks: list[Block], clamped: Flat) -> Bool[Tensor, " unit"]:
    """Units that run after some clamped unit, the clamped units themselves left out.

    An attention layer runs before the MLP of its layer, so it feeds that MLP; an MLP feeds only later layers.
    """
    clamped_blocks = split_by_block(clamped, blocks)
    mask = torch.zeros(offsets(blocks)[-1], dtype=torch.bool)
    for block, start in zip(blocks, offsets(blocks)):
        for source in clamped_blocks:
            feeds_same_layer = source.writer == "attn" and block.writer == "mlp"
            if block.layer > source.layer or (block.layer == source.layer and feeds_same_layer):
                mask[start : start + block.width] = True
    mask[clamped] = False
    return mask


def gap_weights(labels: Labels) -> Float[Tensor, " prompt"]:
    """`gap_weights(labels) @ x` is the harmful mean of `x` minus the harmless mean."""
    return labels.double() / labels.sum() - (~labels).double() / (~labels).sum()


class Resampler:
    """Signed weights `W` so that `W @ x` is the gap of a per-prompt value `x`, once per bootstrap draw."""

    def __init__(self, labels: Labels, draws: int, seed: int):
        generator = torch.Generator().manual_seed(seed)
        self.point = gap_weights(labels)
        rows = [torch.zeros(len(labels), dtype=torch.double) for _ in range(draws)]
        for flag, sign in ((True, 1.0), (False, -1.0)):
            members = (labels == flag).nonzero().flatten()
            picks = members[torch.randint(len(members), (draws, len(members)), generator=generator)]
            for row, pick in zip(rows, picks):
                row.index_add_(0, pick, torch.full((len(members),), sign / len(members), dtype=torch.double))
        self.draws = torch.stack(rows)

    def estimate(self, values: Float[Tensor, "prompt ..."]) -> dict[str, Float[Tensor, "..."]]:
        values = values.double()
        draws = self.draws @ values
        low, high = torch.quantile(draws, torch.tensor([0.025, 0.975], dtype=torch.double), dim=0)
        return {"estimate": self.point @ values, "low": low, "high": high}


def interval(stat: dict[str, Float[Tensor, "..."]], index: int | None = None) -> dict[str, float]:
    pick = (lambda t: t) if index is None else (lambda t: t[index])
    return {key: round(float(pick(value)), 4) for key, value in stat.items()}


class Groups(NamedTuple):
    """Sums of unit writes over groups of units, intact and clamped, per prompt."""

    intact: Float[Tensor, "prompt group"]
    clamped: Float[Tensor, "prompt group"]


def group_sums(intact: PromptUnits, clamped: PromptUnits, groups: list[Flat]) -> Groups:
    return Groups(
        torch.stack([intact[:, g].double().sum(1) for g in groups], 1),
        torch.stack([clamped[:, g].double().sum(1) for g in groups], 1),
    )


def group_rows(sums: Groups, resampler: Resampler, names: list[dict]) -> list[dict]:
    before, after = resampler.estimate(sums.intact), resampler.estimate(sums.clamped)
    change = resampler.estimate(sums.clamped - sums.intact)
    return [
        {**name, "before": interval(before, i), "after": interval(after, i), "change": interval(change, i)}
        for i, name in enumerate(names)
    ]


def ranked_changes(change: UnitValues, allowed: Bool[Tensor, " unit"], count: int) -> tuple[Flat, Flat]:
    """The `count` allowed units that rose most, and the `count` that fell most, by point estimate."""
    rose = change.masked_fill(~allowed, float("-inf")).topk(count).indices
    fell = (-change).masked_fill(~allowed, float("-inf")).topk(count).indices
    return rose, fell


def head_groups(blocks: list[Block], head_dim: int) -> tuple[list[Flat], list[dict]]:
    groups, names = [], []
    for block, start in zip(blocks, offsets(blocks)):
        if block.writer != "attn":
            continue
        for head in range(block.width // head_dim):
            groups.append(torch.arange(start + head * head_dim, start + (head + 1) * head_dim))
            names.append({"writer": "attn", "layer": block.layer, "head": head})
    return groups, names


def block_changes(change: UnitValues, blocks: list[Block]) -> list[dict]:
    return [
        {"writer": b.writer, "layer": b.layer, "change": round(float(change[start : start + b.width].sum()), 4)}
        for b, start in zip(blocks, offsets(blocks))
    ]


def selection_check(
    intact: PromptUnits, clamped: PromptUnits, labels: Labels, allowed: Bool[Tensor, " unit"], count: int
) -> dict:
    """Rank units on one half of the prompts and read the summed change of the chosen units on the other half."""
    odd = torch.arange(len(labels)) % 2 == 1
    result = {}
    for name, (rank_on, read_on) in {"even_to_odd": (~odd, odd), "odd_to_even": (odd, ~odd)}.items():
        gaps = {}
        for half, mask in (("rank", rank_on), ("read", read_on)):
            weights = gap_weights(labels[mask])
            gaps[half] = weights.float() @ clamped[mask] - weights.float() @ intact[mask]
        chosen = gaps["rank"].float().masked_fill(~allowed, float("-inf")).topk(count).indices
        result[name] = {"ranked_half": float(gaps["rank"][chosen].sum()), "other_half": float(gaps["read"][chosen].sum())}
    return result


def unit_names(flat: Flat, blocks: list[Block], head_dim: int) -> list[dict]:
    names = []
    for i in flat.tolist():
        name = unit_name(i, blocks) | {"flat": i}
        if name["writer"] == "attn":
            name["head"] = int(name["neuron"]) // head_dim
        names.append(name)
    return names


def compensation_numbers(
    intact: SiteRead, clamped: SiteRead, clamped_flat: Flat, top_flat: Flat, resampler: Resampler
) -> dict:
    """Direct, total and compensation for a clamped set whose intact writes are `top_flat`, with the checks that tie
    them to the per-unit changes: the gap of the units outside the set, and of every unit's write, against the residual."""
    assert intact.writes is not None and clamped.writes is not None
    outside = torch.ones(intact.writes.shape[1], dtype=torch.bool)
    outside[clamped_flat] = False
    series = {
        "direct": intact.writes[:, top_flat].sum(1, dtype=torch.float64),
        "total": intact.resid_along - clamped.resid_along,
        "residual_gap_intact": intact.resid_along,
        "residual_gap_clamped": clamped.resid_along,
        "unit_writes_gap_intact": intact.writes.sum(1, dtype=torch.float64),
        "unit_writes_gap_clamped": clamped.writes.sum(1, dtype=torch.float64),
        "change_outside_set": clamped.writes[:, outside].sum(1, dtype=torch.float64) - intact.writes[:, outside].sum(1, dtype=torch.float64),
    }
    series["compensation"] = series["direct"] - series["total"]
    return {name: interval(resampler.estimate(value[:, None]), 0) for name, value in series.items()}


def residual_numbers(intact: PerPrompt, clamped: PerPrompt, direct: PerPrompt, resampler: Resampler) -> dict:
    """The same numbers when only residual projections were read, for a clamped set of random units."""
    series = {"direct": direct, "total": intact - clamped, "compensation": direct - (intact - clamped)}
    return {name: interval(resampler.estimate(value[:, None]), 0) for name, value in series.items()}
