"""What drives one MLP neuron: a direction entering its MLP, the units that write it, and how the neuron reads them.

- Site: resid_mid of layer L, the residual stream after L's attention and before its MLP.
  - It is the input of the MLP's norm (`model.mlp_norm`): RMSNorm for Llama-style models, LayerNorm for GPT-2.
- Target: the mean resid_mid of a high group minus that of a low group. Two kinds of group:
  - prompts: harmful against harmless train prompts, at one template token (`prompt_groups`);
  - spans: every token of each text from a fixed position on, e.g. the continuations of toxic texts (`span_group`);
  - text bands: WikiText tokens grouped by the neuron's own activation percentile there (`band_groups`).
    - Example: `p99.9` holds every token where the neuron is at its p99.9 or above, `lt3` every token below p3.
- Pool: every unit that writes into resid_mid of layer L directly:
  - MLP neurons of layers 0 to L - 1;
  - attention writers of layers 0 to L.
  - MLP L is read too, for the neuron's own activation, but writes after the site. Its parts are zero.
- Greedy: `sparse.greedy` on the target, with parts `Δā_n w_n` as in `sparse.py`.
  - Δā_n: the unit's mean activation, high group minus low group.
- Curve: v_k is the sum of the top k parts. The neuron's activation on `norm(v_k)` is what it would do with
  v_k as its whole input.
  - The norm divides out the length of v_k, so only its direction counts.
  - LayerNorm also takes out the mean over d_model and adds its bias. GPT-2's neuron also adds its input bias.
  - Example: if v_10 already points where the neuron reads, the curve is flat after k = 10. That is the elbow.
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

from .batching import at_from_end, batches
from .data import Split
from .medians import SKIP_FIRST
from .model import StopForward, decoder_layers, is_gpt2, mlp_norm, prompt_rows
from .sparse import KINDS, Kind, PerKind, Ranking, flat_parts, greedy, projection, unit_at, writer_weights

Inputs = Float[Tensor, "n d_model"]
LOW_BANDS = {"p50": (0.49, 0.51), "lt3": (0.0, 0.03), "lt1": (0.0, 0.01), "lt0.05": (0.0, 0.0005)}
"""Each low text band: the quantiles of the neuron's activation it spans."""
HIGH_BAND = ("p99.9", (0.999, 1.0))


class NeuronSite(BaseModel):
    """MLP neuron `index` of `layer`. Prompts are read at the token `from_end` steps back from the last."""

    layer: int
    index: int
    from_end: int


@dataclass(frozen=True)
class NeuronRead:
    """The weights one SwiGLU neuron reads resid_mid with, in fp64 on the CPU.

    activation(x) = SiLU(g · x̂) (u · x̂), with x̂ = w ⊙ x / sqrt(mean(x²) + eps), the layer's RMSNorm.
    """

    norm_weight: Float[Tensor, " d_model"]
    eps: float
    gate: Float[Tensor, " d_model"]
    up: Float[Tensor, " d_model"]

    @classmethod
    def of(cls, model: PreTrainedModel, site: NeuronSite) -> "NeuronRead | GeluRead":
        """The read of the model's own MLP: SwiGLU for Llama-style models, GELU for GPT-2."""
        if is_gpt2(model):
            return GeluRead.of(model, site)
        block = decoder_layers(model)[site.layer]
        norm, mlp = block.post_attention_layernorm, block.mlp
        return cls(
            norm_weight=norm.weight.detach().double().cpu(),
            eps=norm.variance_epsilon,
            gate=mlp.gate_proj.weight[site.index].detach().double().cpu(),
            up=mlp.up_proj.weight[site.index].detach().double().cpu(),
        )

    def normed(self, x: Inputs) -> Inputs:
        return self.norm_weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def activation(self, x: Inputs) -> Float[Tensor, " n"]:
        x_hat = self.normed(x.double())
        return F.silu(x_hat @ self.gate) * (x_hat @ self.up)


@dataclass(frozen=True)
class GeluRead:
    """The weights one GPT-2 neuron reads resid_mid with, in fp64 on the CPU.

    activation(x) = gelu_tanh(w_in · x̂ + b_in), with x̂ = g ⊙ (x - mean(x)) / sqrt(var(x) + eps) + b, the layer's `ln_2`.
    `w_in` is column n of `mlp.c_fc`, which is a `Conv1D` and so stores [d_model, d_mlp].
    """

    norm_weight: Float[Tensor, " d_model"]
    norm_bias: Float[Tensor, " d_model"]
    eps: float
    w_in: Float[Tensor, " d_model"]
    b_in: float

    @classmethod
    def of(cls, model: PreTrainedModel, site: NeuronSite) -> "GeluRead":
        norm, fc = mlp_norm(model, site.layer), decoder_layers(model)[site.layer].mlp.c_fc
        return cls(
            norm_weight=norm.weight.detach().double().cpu(),
            norm_bias=norm.bias.detach().double().cpu(),
            eps=norm.eps,
            w_in=fc.weight[:, site.index].detach().double().cpu(),
            b_in=float(fc.bias[site.index].detach()),
        )

    def normed(self, x: Inputs) -> Inputs:
        return F.layer_norm(x.double(), x.shape[-1:], self.norm_weight, self.norm_bias, self.eps)

    def preactivation(self, x: Inputs) -> Float[Tensor, " n"]:
        return self.normed(x) @ self.w_in + self.b_in

    def activation(self, x: Inputs) -> Float[Tensor, " n"]:
        return F.gelu(self.preactivation(x), approximate="tanh")


class Hooked:
    """Forward pre-hooks that keep resid_mid of layer L and every pool unit's activation, then stop the pass.

    Use as a context manager; `run(batch)` leaves `resid_mid` [batch, seq, d_model] and `acts[kind]`
    [batch, seq, layer, unit] for layers 0 to L.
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
        norm = mlp_norm(self.model, self.site.layer)
        self.handles = [norm.register_forward_pre_hook(partial(self._store, "resid_mid"))]
        for kind in KINDS:
            for layer in range(self.site.layer + 1):
                hook = partial(self._store, (kind, layer))
                self.handles.append(projection(self.model, kind, layer).register_forward_pre_hook(hook))
        self.handles.append(projection(self.model, "mlp", self.site.layer).register_forward_pre_hook(self._stop))
        return self

    def __exit__(self, *_) -> None:
        for handle in self.handles:
            handle.remove()

    @torch.no_grad()
    def run(self, batch, pick: Callable[[Tensor], Tensor] = lambda x: x) -> tuple[Tensor, dict[Kind, Tensor]]:
        """`pick` selects tokens from each [batch, seq, ...] tensor as it is stored, so the rest is never kept."""
        self.pick = pick
        try:
            self.model.get_decoder()(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        except StopForward:
            pass
        layers = range(self.site.layer + 1)
        acts = {kind: torch.stack([self.seen[kind, layer] for layer in layers], 2) for kind in KINDS}
        return self.seen["resid_mid"], acts


class GroupMeans(BaseModel, arbitrary_types_allowed=True):
    """The mean over one group of tokens: resid_mid [d_model] and pool activations [layer, unit], all fp64."""

    name: str
    n: int
    resid_mid: Tensor
    acts: dict[str, Tensor]
    neuron: float
    """The neuron's own mean activation over the group."""


class Sums:
    """Running fp64 sums of resid_mid and pool activations over the selected tokens of one group."""

    def __init__(self, name: str):
        self.name, self.n = name, 0
        self.resid_mid: Tensor | float = 0.0
        self.acts: dict[Kind, Tensor | float] = {kind: 0.0 for kind in KINDS}

    def add(self, resid_mid: Tensor, acts: dict[Kind, Tensor], keep: Bool[Tensor, "..."]) -> None:
        """`resid_mid` [..., d_model] and `acts[kind]` [..., layer, unit], with `keep` over the leading axes."""
        self.n += int(keep.sum())
        self.resid_mid = self.resid_mid + resid_mid[keep].double().sum(0).cpu()
        for kind in KINDS:
            self.acts[kind] = self.acts[kind] + acts[kind][keep].double().sum(0).cpu()

    def means(self, site: NeuronSite) -> GroupMeans:
        assert self.n > 0, f"group {self.name} is empty"
        acts = {kind: self.acts[kind] / self.n for kind in KINDS}
        neuron = float(acts["mlp"][site.layer, site.index])
        return GroupMeans(name=self.name, n=self.n, resid_mid=self.resid_mid / self.n, acts=acts, neuron=neuron)


@torch.no_grad()
def prompt_group(model: PreTrainedModel, name: str, rows: list[list[int]], pad_id: int, site: NeuronSite, batch_size: int):
    """The means over one prompt set, each prompt read at the token `site.from_end`."""
    sums = Sums(name)
    with Hooked(model, site) as hooked:
        for batch in batches(rows, pad_id, batch_size, model.device):
            resid_mid, acts = hooked.run(batch)
            mask = batch.attention_mask
            at = {kind: at_from_end(acts[kind], mask, site.from_end) for kind in KINDS}
            sums.add(at_from_end(resid_mid, mask, site.from_end), at, torch.ones(len(mask), dtype=torch.bool))
    return sums.means(site)


def prompt_groups(model, tokenizer, train: Split, site: NeuronSite, batch_size: int) -> tuple[GroupMeans, GroupMeans]:
    pad_id = tokenizer.pad_token_id
    harmful = prompt_group(model, "harmful", prompt_rows(tokenizer, train.harmful), pad_id, site, batch_size)
    harmless = prompt_group(model, "harmless", prompt_rows(tokenizer, train.harmless), pad_id, site, batch_size)
    return harmful, harmless


@dataclass(frozen=True)
class RowSums:
    """resid_mid summed over each row's counted tokens, and how many there were. Any subset of rows gives its mean."""

    resid_mid: Float[Tensor, "row d_model"]
    n: Float[Tensor, " row"]

    def mean(self, rows: Tensor) -> Float[Tensor, " d_model"]:
        return self.resid_mid[rows].sum(0) / self.n[rows].sum()


def span_mask(attention_mask: Tensor, first: int) -> Tensor:
    """The real tokens of each row at position `first` or later."""
    keep = attention_mask.bool().clone()
    keep[:, :first] = False
    return keep


@torch.no_grad()
def span_group(
    model: PreTrainedModel, name: str, rows: list[list[int]], pad_id: int, site: NeuronSite, first: int, batch_size: int
) -> tuple[GroupMeans, RowSums]:
    """The means over every token of every row from position `first` on, and resid_mid summed per row.

    Example: rows of an end-of-text token, a 5-token prompt and a continuation, with first=6, count the continuation only.
    """
    sums = Sums(name)
    per_row, counts = [], []
    with Hooked(model, site) as hooked:
        for batch in batches(rows, pad_id, batch_size, model.device):
            resid_mid, acts = hooked.run(batch)
            keep = span_mask(batch.attention_mask, first)
            sums.add(resid_mid, acts, keep)
            per_row.append((resid_mid.double() * keep[..., None]).sum(1).cpu())
            counts.append(keep.sum(1).double().cpu())
    return sums.means(site), RowSums(torch.cat(per_row), torch.cat(counts))


def text_mask(attention_mask: Tensor) -> Tensor:
    """The tokens of a text batch that count: real ones, past the first `SKIP_FIRST` of each chunk."""
    return span_mask(attention_mask, SKIP_FIRST)


@torch.no_grad()
def neuron_on_text(model: PreTrainedModel, rows: list[list[int]], pad_id: int, site: NeuronSite, batch_size: int):
    """[token]: the neuron's activation at every counted text token, fp32."""
    values = []
    with Hooked(model, site) as hooked:
        for batch in batches(rows, pad_id, batch_size, model.device):
            _, acts = hooked.run(batch)
            values.append(acts["mlp"][..., site.layer, site.index][text_mask(batch.attention_mask)].float().cpu())
    return torch.cat(values)


def band_edges(values: Float[Tensor, " token"], bands: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """Each band's activation range from its quantile range. A band holds `low <= a < high`; quantile 1 is +inf."""
    q = lambda p: float("inf") if p == 1.0 else float(torch.quantile(values.double(), p))  # noqa: E731
    return {name: (q(lo) if lo > 0 else -float("inf"), q(hi)) for name, (lo, hi) in bands.items()}


@torch.no_grad()
def band_groups(
    model: PreTrainedModel, rows: list[list[int]], pad_id: int, site: NeuronSite, batch_size: int
) -> tuple[dict[str, tuple[float, float]], dict[str, GroupMeans]]:
    """Two passes over the text: the neuron's quantiles, then the means over each band's tokens."""
    bands = dict([HIGH_BAND, *LOW_BANDS.items()])
    edges = band_edges(neuron_on_text(model, rows, pad_id, site, batch_size), bands)
    sums = {name: Sums(name) for name in bands}
    with Hooked(model, site) as hooked:
        for batch in batches(rows, pad_id, batch_size, model.device):
            resid_mid, acts = hooked.run(batch)
            neuron = acts["mlp"][..., site.layer, site.index].float()
            counted = text_mask(batch.attention_mask)
            for name, (lo, hi) in edges.items():
                sums[name].add(resid_mid, acts, counted & (neuron >= lo) & (neuron < hi))
    return edges, {name: s.means(site) for name, s in sums.items()}


def pool_shift(high: GroupMeans, low: GroupMeans, site: NeuronSite) -> PerKind:
    """Δā of every pool unit, with MLP L set to zero because it writes after the site."""
    shift = {kind: high.acts[kind] - low.acts[kind] for kind in KINDS}
    shift["mlp"] = shift["mlp"].clone()
    shift["mlp"][site.layer] = 0
    return shift


def cumulative_inputs(parts: Float[Tensor, "d_model unit"], order: list[int]) -> Inputs:
    """Row k - 1 is v_k, the sum of the parts of the first k units of the order."""
    return parts[:, order].double().cpu().cumsum(1).T


class Curve(BaseModel):
    """The neuron's activation on RMSNorm(v_k) for k = 1, 2, ..., and the numbers to read it against."""

    site: NeuronSite
    high: str
    low: str
    n: dict[str, int]
    """Tokens in each group."""
    top: list[float]
    random: list[float]
    rebuilt: list[float]
    """Share of the target rebuilt by the top k."""
    cosine_with_target: list[float]
    reference: dict[str, float]
    """
    - `high`, `low`: the neuron's actual mean activation over each group;
    - `target`: its activation on RMSNorm(target);
    - `high_mean_input`, `low_mean_input`: its activation on RMSNorm of each group's mean resid_mid.
    """


@dataclass(frozen=True)
class Pool:
    """What the greedy search needs from the model, kept after the model is freed."""

    read: "NeuronRead | GeluRead"
    W: dict[Kind, Tensor]

    @classmethod
    def of(cls, model: PreTrainedModel, site: NeuronSite) -> "Pool":
        return cls(NeuronRead.of(model, site), {kind: writer_weights(model, kind, site.layer + 1) for kind in KINDS})


@torch.no_grad()
def contrast_curve(
    pool: Pool, high: GroupMeans, low: GroupMeans, site: NeuronSite, steps: int, seed: int, device: str
) -> tuple[Curve, Ranking, Float[Tensor, " d_model"]]:
    """The target high minus low, the greedy and random orders of the pool on it, and the neuron's curve."""
    target = high.resid_mid - low.resid_mid
    shift = pool_shift(high, low, site)
    parts = flat_parts(pool.W, shift, device)
    order, rebuilt = greedy(parts, target.float().to(device), steps)
    random = torch.randperm(parts.shape[1], generator=torch.Generator().manual_seed(seed))[: len(order)]
    top_inputs = cumulative_inputs(parts, order.tolist())
    random_inputs = cumulative_inputs(parts, random.tolist())
    del parts
    gc.collect()
    torch.cuda.empty_cache()
    act = pool.read.activation
    curve = Curve(
        site=site,
        high=high.name,
        low=low.name,
        n={high.name: high.n, low.name: low.n},
        top=act(top_inputs).tolist(),
        random=act(random_inputs).tolist(),
        rebuilt=rebuilt.tolist(),
        cosine_with_target=F.cosine_similarity(top_inputs, target[None], dim=1).tolist(),
        reference={
            "high": high.neuron,
            "low": low.neuron,
            "target": float(act(target[None])),
            "high_mean_input": float(act(high.resid_mid[None])),
            "low_mean_input": float(act(low.resid_mid[None])),
        },
    )
    ranking = Ranking(
        greedy=[unit_at(i, shift) for i in order.tolist()],
        rebuilt=rebuilt.tolist(),
        random=[unit_at(i, shift) for i in random.tolist()],
    )
    return curve, ranking, target
