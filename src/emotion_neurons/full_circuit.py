"""The whole circuit behind one neuron, traced depth first.

- Every node is traced with `neuron_input.trace` over every writer (MLP neurons and attention writers).
- Its cutoff is `circuit.settled_at` of its curve.
- Its children are the MLP neurons ranked before the cutoff, at most `max_children` of them, in rank order.
  - Attention writers stay in the trace but are never children.
  - A node whose curve never settles takes its children from the whole greedy order.
- Depth first over a stack. Each neuron is pushed once, the first time any node lists it, and traced when popped.
  - A node pushes its children not yet pushed, top-ranked last, so its top new child is traced next.
  - A child pushed earlier by another node keeps its place in the stack: being listed again does not move it up.
  - Example: L21 #9986 pushes L20 #9706, L19 #4093, ...; L20 #9706 is traced next. Its top child is L19 #4093, already
    pushed, so its top new child, L18 #9835, goes next. L19 #4093 is traced when the stack gets back to it.
- A layer-0 neuron has no MLP neurons below it, so it is a leaf.
- All nodes read their input from one pass (`layer_means`): every layer's resid_mid and every unit's mean activation.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import torch
from jaxtyping import Float
from torch import Tensor
from transformers import PreTrainedModel

from .batching import at_from_end, batches
from .circuit import settled_at
from .model import decoder_layers
from .neuron_input import Curve, GroupMeans, Hooked, NeuronSite
from .sparse import KINDS, PerKind, Ranking, Unit


class HookedLayers(Hooked):
    """`Hooked`, plus the resid_mid of every layer below the site's."""

    def __enter__(self) -> "HookedLayers":
        super().__enter__()
        for layer in range(self.site.layer):
            norm = decoder_layers(self.model)[layer].post_attention_layernorm
            self.handles.append(norm.register_forward_pre_hook(partial(self._store, ("resid_mid", layer))))
        return self

    def resid_mids(self, top: Float[Tensor, "*token d_model"]) -> Float[Tensor, "*token layer d_model"]:
        """resid_mid of layers 0 to the site's, given the site's own from `run`."""
        return torch.stack([*(self.seen["resid_mid", layer] for layer in range(self.site.layer)), top], -2)


@dataclass(frozen=True)
class LayerMeans:
    """Means over one group of examples at every layer up to a top layer, in fp64."""

    name: str
    n: int
    resid_mid: Float[Tensor, "layer d_model"]
    acts: PerKind
    """[layer, unit] per kind."""

    def at(self, site: NeuronSite) -> GroupMeans:
        """The group means `neuron_input.trace` reads for one neuron: its own layer's input and the units up to it."""
        acts = {kind: self.acts[kind][: site.layer + 1] for kind in KINDS}
        neuron = float(acts["mlp"][site.layer, site.index])
        return GroupMeans(name=self.name, n=self.n, resid_mid=self.resid_mid[site.layer], acts=acts, neuron=neuron)


@torch.no_grad()
def layer_means(
    model: PreTrainedModel, name: str, rows: list[list[int]], pad_id: int, top: NeuronSite, batch_size: int
) -> LayerMeans:
    """The means over one prompt set, each prompt read at the token `top.from_end`, for layers 0 to `top.layer`."""
    n, resid_mid = 0, 0.0
    acts: dict = {kind: 0.0 for kind in KINDS}
    with HookedLayers(model, top) as hooked:
        for batch in batches(rows, pad_id, batch_size, model.device):
            pick = partial(at_from_end, attention_mask=batch.attention_mask, from_end=top.from_end)
            top_resid, batch_acts = hooked.run(batch, pick)
            n += len(top_resid)
            resid_mid = resid_mid + hooked.resid_mids(top_resid).double().sum(0).cpu()
            for kind in KINDS:
                acts[kind] = acts[kind] + batch_acts[kind].double().sum(0).cpu()
    return LayerMeans(name=name, n=n, resid_mid=resid_mid / n, acts={kind: acts[kind] / n for kind in KINDS})


class Child(NamedTuple):
    rank: int
    """1-based rank in the parent's greedy order."""
    unit: Unit


def children_of(ranking: Ranking, cutoff: int | None, max_children: int) -> list[Child]:
    """The MLP neurons ranked before the cutoff, at most `max_children`, in rank order."""
    ranked = ranking.greedy if cutoff is None else ranking.greedy[:cutoff]
    mlp = [Child(rank, unit) for rank, unit in enumerate(ranked, 1) if unit.kind == "mlp"]
    return mlp[:max_children]


class Traced(NamedTuple):
    site: NeuronSite
    curve: Curve
    ranking: Ranking
    cutoff: int | None
    children: list[Child]


TraceSite = Callable[[NeuronSite], tuple[Curve, Ranking]]
"""Traces one neuron, or loads it if an earlier run saved it."""


def depth_first(root: NeuronSite, trace_site: TraceSite, max_children: int, max_nodes: int) -> Iterator[Traced]:
    """The traced nodes in depth-first order, root first.

    The order depends only on the rankings. A resumed run that loads saved nodes replays the same order, then goes on.
    """
    stack, queued = [root], {(root.layer, root.index)}
    for _ in range(max_nodes):
        if not stack:
            return
        site = stack.pop()
        curve, ranking = trace_site(site)
        cutoff = settled_at(curve.top, curve.on_target)
        children = children_of(ranking, cutoff, max_children)
        yield Traced(site, curve, ranking, cutoff, children)
        for child in reversed(children):
            where = (child.unit.layer, child.unit.index)
            if where not in queued:
                queued.add(where)
                stack.append(NeuronSite(layer=child.unit.layer, index=child.unit.index, from_end=site.from_end))
