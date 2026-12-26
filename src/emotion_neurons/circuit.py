"""A chain back through the refusal circuit: from one neuron, step to the MLP neuron that builds most of its input.

- Each node is traced with `neuron_input.trace`, on its whole input: the mean resid_mid, high minus low group.
- Three pools per node: every writer unit, MLP neurons only, attention writers only.
  - Each pool gets its own greedy order. The target is the whole input in all three.
- The next node is the first MLP neuron of the every-writer order. Attention writers are passed over.
- The walk stops after it traces a node in `last_layer` or below.
  - Example, last_layer 18: L21 #9986, then L20 #9706, then L19 #4093, then a neuron in layer 18 or below.
"""

import gc
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .medians import UnitKey, key
from .neuron_input import Curve, GroupMeans, NeuronSite, Weights, trace
from .percentiles import percentile
from .sparse import Kind, Ranking, Unit

POOLS: dict[str, list[Kind]] = {"all": ["mlp", "attn"], "mlp": ["mlp"], "attn": ["attn"]}

ReadGroups = Callable[[NeuronSite], tuple[GroupMeans, GroupMeans]]
"""The high and low group means of a neuron's input, e.g. harmful and harmless prompts at r's token."""


@dataclass(frozen=True)
class Node:
    """One traced neuron of the chain."""

    site: NeuronSite
    high: GroupMeans
    low: GroupMeans
    curves: dict[str, Curve]
    """Per pool."""
    rankings: dict[str, Ranking]
    """Per pool."""
    target: Float[Tensor, " d_model"]


def next_site(ranking: Ranking, from_end: int) -> NeuronSite:
    """The first MLP neuron of the greedy order, read at the same token."""
    mlp = [unit for unit in ranking.greedy if unit.kind == "mlp"]
    assert mlp, f"no MLP neuron in the {len(ranking.greedy)} greedy steps"
    unit = mlp[0]
    return NeuronSite(layer=unit.layer, index=unit.index, from_end=from_end)


def trace_node(weights: Weights, high: GroupMeans, low: GroupMeans, site: NeuronSite, steps: int, seed: int, device: str) -> Node:
    curves, rankings, targets = {}, {}, []
    for name, pool in POOLS.items():
        curves[name], rankings[name], target = trace(weights, high, low, site, steps, seed, device, pool)
        targets.append(target)
    return Node(site, high, low, curves, rankings, targets[0])


def free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def walk(
    model: PreTrainedModel, read_groups: ReadGroups, root: NeuronSite, last_layer: int, steps: int, seed: int, device: str
) -> Iterator[Node]:
    """The traced nodes, root first.

    The model sits on the CPU during each greedy search, because the parts of every unit (about 6 GB for
    Qwen3-8B at layer 21) and the model do not fit on a 24 GB GPU together. It is back on `device` for each read.
    """
    site = root
    while True:
        model.to(device)
        high, low = read_groups(site)
        weights = Weights.of(model, site)
        model.to("cpu")
        free_gpu()
        node = trace_node(weights, high, low, site, steps, seed, device)
        del weights
        free_gpu()
        yield node
        if site.layer <= last_layer:
            return
        site = next_site(node.rankings["all"], site.from_end)


class UnitPercentile(BaseModel):
    """Where one unit's group means sit among its own activations on general text."""

    rank: int
    kind: Kind
    layer: int
    index: int
    shift: float
    """High mean minus low mean."""
    high_mean: float
    high_percentile: float
    low_mean: float
    low_percentile: float


def unit_percentiles(node: Node, units: list[Unit], text: dict[UnitKey, Float[Tensor, " token"]]) -> list[UnitPercentile]:
    """The units in rank order, each with its high and low means as percentiles of `text`.

    Example: a high percentile of 99.95 means only 1 in 2000 text tokens is above the unit's high mean.
    """
    rows = []
    for rank, unit in enumerate(units, 1):
        high = float(node.high.acts[unit.kind][unit.layer, unit.index])
        low = float(node.low.acts[unit.kind][unit.layer, unit.index])
        values = text[key(unit)]
        rows.append(
            UnitPercentile(
                rank=rank,
                kind=unit.kind,
                layer=unit.layer,
                index=unit.index,
                shift=unit.shift,
                high_mean=high,
                high_percentile=percentile(values, high),
                low_mean=low,
                low_percentile=percentile(values, low),
            )
        )
    return rows
