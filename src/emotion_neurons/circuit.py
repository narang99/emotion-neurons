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


SETTLE_FLOOR = 0.9
SETTLE_TOLERANCE = 0.2


def settled_at(curve: list[float], target: float, floor: float = SETTLE_FLOOR, tolerance: float = SETTLE_TOLERANCE) -> int | None:
    """The first k where the curve has stopped moving, at or near the target's level. None if it never does.

    - Share: the curve divided by the target, so the target's side is positive and the target itself is 1.
    - Settled at k: the share at k is at least `floor`, and from k to 2k it moves by at most `tolerance` times it.
    - The window doubles with k because the graph is read in log k: units after the first hundred change little each.
    - Looking only one doubling ahead finds the first plateau. A later sag, as after an overshoot, does not move it.
    - The window must be whole: k runs only up to half the curve's length. A window cut short by the end of the
      curve is too short to show a plateau (at k = 986 of 1000 it would hold 15 points).

    Example, target 10, floor 0.9, tolerance 0.2: curve [2, 9, 20, 19, 18, 15, 16, 17, 16, 16].
    - k = 2: share 0.9, but k = 2 to 4 spans 0.9 to 2.0. Not settled.
    - k = 3: share 2.0, k = 3 to 6 spans 1.5 to 2.0, a move of 0.5 against 0.2 * 2.0 = 0.4. Not settled.
    - k = 4: share 1.9, k = 4 to 8 spans 1.5 to 1.9, a move of 0.4 against 0.38. Not settled.
    - k = 5: share 1.8, k = 5 to 10 spans 1.5 to 1.8, a move of 0.3 against 0.36. Settled at k = 5.
    """
    share = [value / target for value in curve]
    for k in range(1, len(share) // 2 + 1):
        window = share[k - 1 : 2 * k]
        if share[k - 1] >= floor and max(window) - min(window) <= tolerance * share[k - 1]:
            return k
    return None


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
