"""What drives one MLP neuron: a direction entering its MLP, the units that write it, and how the neuron reads them.

- Site: resid_mid of layer L, the residual stream after L's attention and before its MLP.
- Target: the mean resid_mid of a high group of examples minus that of a low group, e.g. harmful minus harmless prompts.
- Pool: every unit that writes into the site directly.
  - MLP neurons of layers 0 to L - 1, and attention writers of layers 0 to L.
- Part of a unit: its mean activation over the high group minus that over the low group, times the vector it writes.
- Greedy order: `sparse.greedy` adds the unit whose part rebuilds most of what is still missing from the target.
- Curve: v_k is the sum of the first k parts. The curve is the neuron's activation if v_k were its whole input.
  - The MLP reads RMSNorm(v_k), so only the direction of v_k counts, not its length.
  - Example: if v_3 already points where the neuron reads, the curve jumps by k = 3.
"""

import gc
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .batching import Batch, at_from_end, batches
from .model import StopForward, decoder_layers
from .sparse import KINDS, Kind, PerKind, Ranking, flat_parts, greedy, projection, unit_at, writer_weights

Pick = Callable[[Tensor], Tensor]
"""Selects tokens from a [batch, seq, ...] tensor."""


class NeuronSite(BaseModel):
    """MLP neuron `index` of `layer`. Prompts are read at the token `from_end` steps back from the last."""

    layer: int
    index: int
    from_end: int

    @property
    def name(self) -> str:
        return f"L{self.layer}_{self.index}"


@dataclass(frozen=True)
class NeuronRead:
    """The weights one SwiGLU neuron reads resid_mid with, in fp64 on the CPU.

    activation(x) = SiLU(gate · x̂) (up · x̂), with x̂ = RMSNorm(x).
    """

    norm_weight: Float[Tensor, " d_model"]
    eps: float
    gate: Float[Tensor, " d_model"]
    up: Float[Tensor, " d_model"]

    @classmethod
    def of(cls, model: PreTrainedModel, site: NeuronSite) -> "NeuronRead":
        block = decoder_layers(model)[site.layer]
        norm, mlp = block.post_attention_layernorm, block.mlp
        return cls(
            norm_weight=norm.weight.detach().double().cpu(),
            eps=norm.variance_epsilon,
            gate=mlp.gate_proj.weight[site.index].detach().double().cpu(),
            up=mlp.up_proj.weight[site.index].detach().double().cpu(),
        )

    def activation(self, x: Float[Tensor, "n d_model"]) -> Float[Tensor, " n"]:
        x = x.double()
        x_hat = self.norm_weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return F.silu(x_hat @ self.gate) * (x_hat @ self.up)


class Hooked:
    """Reads resid_mid of layer L, and every unit's activation in layers 0 to L. The pass stops at MLP L.

    Example: with Hooked(model, site) as hooked: resid_mid, acts = hooked.run(batch, pick)
    """

    def __init__(self, model: PreTrainedModel, site: NeuronSite):
        self.model, self.site = model, site
        self.seen: dict = {}

    def _store(self, key, _module, args) -> None:
        self.seen[key] = self.pick(args[0])

    @staticmethod
    def _stop(_module, _args) -> None:
        raise StopForward

    def __enter__(self) -> "Hooked":
        block = decoder_layers(self.model)[self.site.layer]
        self.handles = [block.post_attention_layernorm.register_forward_pre_hook(partial(self._store, "resid_mid"))]
        for kind in KINDS:
            for layer in range(self.site.layer + 1):
                hook = partial(self._store, (kind, layer))
                self.handles.append(projection(self.model, kind, layer).register_forward_pre_hook(hook))
        self.handles.append(block.mlp.down_proj.register_forward_pre_hook(self._stop))
        return self

    def __exit__(self, *_) -> None:
        for handle in self.handles:
            handle.remove()

    @torch.no_grad()
    def run(self, batch: Batch, pick: Pick) -> tuple[Float[Tensor, "*token d_model"], dict[Kind, Tensor]]:
        """resid_mid, and the activations [*token, layer, unit] per kind, at the tokens `pick` selects."""
        self.pick = pick
        try:
            self.model.get_decoder()(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        except StopForward:
            pass
        layers = range(self.site.layer + 1)
        acts = {kind: torch.stack([self.seen[kind, layer] for layer in layers], -2) for kind in KINDS}
        return self.seen["resid_mid"], acts


@dataclass(frozen=True)
class GroupMeans:
    """Means over one group of examples, in fp64."""

    name: str
    n: int
    resid_mid: Float[Tensor, " d_model"]
    acts: PerKind
    """[layer, unit] per kind."""
    neuron: float
    """The target neuron's own mean activation."""


class Sums:
    """Running sums over the examples of one group."""

    def __init__(self, name: str):
        self.name, self.n = name, 0
        self.resid_mid: Tensor | float = 0.0
        self.acts: dict[Kind, Tensor | float] = {kind: 0.0 for kind in KINDS}

    def add(self, resid_mid: Float[Tensor, "*token d_model"], acts: dict[Kind, Tensor], keep: Bool[Tensor, "*token"]) -> None:
        self.n += int(keep.sum())
        self.resid_mid = self.resid_mid + resid_mid[keep].double().sum(0).cpu()
        for kind in KINDS:
            self.acts[kind] = self.acts[kind] + acts[kind][keep].double().sum(0).cpu()

    def means(self, site: NeuronSite) -> GroupMeans:
        assert self.n > 0, f"group {self.name} is empty"
        acts = {kind: self.acts[kind] / self.n for kind in KINDS}
        neuron = float(acts["mlp"][site.layer, site.index])
        return GroupMeans(name=self.name, n=self.n, resid_mid=self.resid_mid / self.n, acts=acts, neuron=neuron)


def prompt_means(
    model: PreTrainedModel, name: str, rows: list[list[int]], pad_id: int, site: NeuronSite, batch_size: int
) -> GroupMeans:
    """The means over one prompt set, each prompt read at the token `site.from_end`."""
    sums = Sums(name)
    with Hooked(model, site) as hooked:
        for batch in batches(rows, pad_id, batch_size, model.device):
            pick = partial(at_from_end, attention_mask=batch.attention_mask, from_end=site.from_end)
            resid_mid, acts = hooked.run(batch, pick)
            sums.add(resid_mid, acts, keep=torch.ones(len(resid_mid), dtype=torch.bool))
    return sums.means(site)


@dataclass(frozen=True)
class Weights:
    """The weights `trace` needs, so the model can be freed before the greedy search."""

    read: NeuronRead
    write: dict[Kind, Tensor]

    @classmethod
    def of(cls, model: PreTrainedModel, site: NeuronSite) -> "Weights":
        return cls(NeuronRead.of(model, site), {kind: writer_weights(model, kind, site.layer + 1) for kind in KINDS})


class Curve(BaseModel):
    """The neuron's activation on the first k parts, for k = 1, 2, ..., and the numbers to read it against."""

    site: NeuronSite
    high: str
    low: str
    n: dict[str, int]
    """Examples in each group."""
    actual: dict[str, float]
    """The neuron's real mean activation over each group."""
    on_target: float
    """Its activation if the whole target were its input."""
    top: list[float]
    """Units in greedy order."""
    random: list[float]
    """Units in random order."""
    rebuilt: list[float]
    """Share of the target the top k rebuild."""
    cosine_with_target: list[float]


def unit_shifts(high: GroupMeans, low: GroupMeans, site: NeuronSite, pool: list[Kind]) -> PerKind:
    """Mean activation, high minus low. MLP L is set to zero, because it writes after the site.

    Kinds outside `pool` are set to zero too: their parts are then zero, and greedy never adds them.
    """
    shifts = {kind: high.acts[kind] - low.acts[kind] if kind in pool else torch.zeros_like(high.acts[kind]) for kind in KINDS}
    shifts["mlp"][site.layer] = 0
    return shifts


def cumulative_sums(parts: Float[Tensor, "d_model unit"], order: list[int]) -> Float[Tensor, "k d_model"]:
    """Row k - 1 is v_k, the sum of the first k parts of the order."""
    return parts[:, order].double().cpu().cumsum(1).T


@torch.no_grad()
def trace(
    weights: Weights,
    high: GroupMeans,
    low: GroupMeans,
    site: NeuronSite,
    steps: int,
    seed: int,
    device: str,
    pool: list[Kind] = KINDS,
) -> tuple[Curve, Ranking, Float[Tensor, " d_model"]]:
    """The neuron's curve, the units in greedy and random order, and the target.

    `pool` limits the units to some kinds, e.g. `["mlp"]`. The target stays the whole input.
    """
    target = high.resid_mid - low.resid_mid
    shifts = unit_shifts(high, low, site, pool)
    parts = flat_parts(weights.write, shifts, device)
    order, rebuilt = greedy(parts, target.float().to(device), steps)
    random = torch.randperm(parts.shape[1], generator=torch.Generator().manual_seed(seed))[: len(order)]
    top_sums = cumulative_sums(parts, order.tolist())
    random_sums = cumulative_sums(parts, random.tolist())
    del parts
    gc.collect()
    torch.cuda.empty_cache()
    curve = Curve(
        site=site,
        high=high.name,
        low=low.name,
        n={group.name: group.n for group in (high, low)},
        actual={group.name: group.neuron for group in (high, low)},
        on_target=float(weights.read.activation(target[None])),
        top=weights.read.activation(top_sums).tolist(),
        random=weights.read.activation(random_sums).tolist(),
        rebuilt=rebuilt.tolist(),
        cosine_with_target=F.cosine_similarity(top_sums, target[None], dim=1).tolist(),
    )
    ranking = Ranking(
        greedy=[unit_at(i, shifts) for i in order.tolist()],
        rebuilt=rebuilt.tolist(),
        random=[unit_at(i, shifts) for i in random.tolist()],
    )
    return curve, ranking, target
