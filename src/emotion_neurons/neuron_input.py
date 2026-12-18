"""What drives one MLP neuron: the direction entering its MLP, the units that write it, and how the neuron reads them.

- Site: resid_mid of layer L, the residual stream after L's attention and before its MLP, at one template token.
  - It is the input of `post_attention_layernorm`; the MLP reads `RMSNorm(resid_mid)`.
- Target: harmful minus harmless mean of resid_mid over the train prompts.
- Pool: every unit that writes into resid_mid of layer L directly:
  - MLP neurons of layers 0 to L - 1;
  - attention writers of layers 0 to L.
  - MLP L is read at the site too, for the neuron's own activation, but writes after it. Its parts are zero.
- Greedy: `sparse.greedy` on the target, with parts `Δā_n w_n` as in `sparse.py`.
- Curve: v_k is the sum of the top k parts. The neuron's activation on `RMSNorm(v_k)` is what it would do with
  v_k as its whole input.
  - RMSNorm divides out the length of v_k, so only its direction counts.
  - Example: if v_10 already points where the neuron reads, the curve is flat after k = 10. That is the elbow.
"""

import gc
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .batching import at_from_end, batches
from .data import Split
from .model import Model, StopForward, decoder_layers, load, prompt_rows
from .sparse import KINDS, Kind, PerKind, Ranking, flat_parts, greedy, projection, unit_at, writer_weights

Inputs = Float[Tensor, "n d_model"]


class NeuronSite(BaseModel):
    """MLP neuron `index` of `layer`, read at the token `from_end` steps back from the last."""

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
    def of(cls, model: PreTrainedModel, site: NeuronSite) -> "NeuronRead":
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


class Captured(BaseModel, arbitrary_types_allowed=True):
    """Per prompt: resid_mid at the site (fp64), and every pool unit's activation there (fp32, [prompt, layer, unit])."""

    resid_mid: Tensor
    acts: dict[str, Tensor]

    def neuron(self, site: NeuronSite) -> Float[Tensor, " prompt"]:
        """The neuron's actual activation: the input of `down_proj` at its index."""
        return self.acts["mlp"][:, site.layer, site.index].double()


@torch.no_grad()
def capture(model: PreTrainedModel, rows: list[list[int]], pad_id: int, site: NeuronSite, batch_size: int) -> Captured:
    """One forward pass per batch, stopped once MLP L's activations are read."""
    seen: dict = {}

    def store(key, _module, args) -> None:
        seen[key] = args[0]

    def stop(_module, _args) -> None:
        raise StopForward

    block = decoder_layers(model)[site.layer]
    handles = [block.post_attention_layernorm.register_forward_pre_hook(partial(store, "resid_mid"))]
    for kind in KINDS:
        for layer in range(site.layer + 1):
            handles.append(projection(model, kind, layer).register_forward_pre_hook(partial(store, (kind, layer))))
    handles.append(block.mlp.down_proj.register_forward_pre_hook(stop))
    resid, acts = [], {kind: [] for kind in KINDS}
    try:
        for batch in batches(rows, pad_id, batch_size, model.device):
            try:
                model.get_decoder()(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
            except StopForward:
                pass
            mask = batch.attention_mask
            resid.append(at_from_end(seen["resid_mid"], mask, site.from_end).double().cpu())
            for kind in KINDS:
                layers = [at_from_end(seen[kind, layer], mask, site.from_end) for layer in range(site.layer + 1)]
                acts[kind].append(torch.stack(layers, 1).float().cpu())
    finally:
        for handle in handles:
            handle.remove()
    return Captured(resid_mid=torch.cat(resid), acts={kind: torch.cat(acts[kind]) for kind in KINDS})


def pool_shift(harmful: Captured, harmless: Captured, site: NeuronSite) -> PerKind:
    """Δā of every pool unit, with MLP L set to zero because it writes after the site."""
    shift = {kind: harmful.acts[kind].double().mean(0) - harmless.acts[kind].double().mean(0) for kind in KINDS}
    shift["mlp"][site.layer] = 0
    return shift


def cumulative_inputs(parts: Float[Tensor, "d_model unit"], order: list[int]) -> Inputs:
    """Row k - 1 is v_k, the sum of the parts of the first k units of the order."""
    return parts[:, order].double().cpu().cumsum(1).T


class Curve(BaseModel):
    """The neuron's activation on RMSNorm(v_k) for k = 1, 2, ..., and the numbers to read it against."""

    site: NeuronSite
    top: list[float]
    random: list[float]
    rebuilt: list[float]
    """Share of the target rebuilt by the top k."""
    cosine_with_target: list[float]
    reference: dict[str, float]
    """
    - `harmful`, `harmless`: the neuron's actual mean activation on the train prompts;
    - `target`: its activation on RMSNorm(target);
    - `harmful_mean_input`, `harmless_mean_input`: its activation on RMSNorm of the mean resid_mid.
    """
    recompute_error: float
    """Largest gap between `NeuronRead.activation` of a prompt's resid_mid and the neuron's captured activation."""


@torch.no_grad()
def neuron_curve(
    model_cfg: Model, device: str, train: Split, site: NeuronSite, steps: int, seed: int, batch_size: int
) -> tuple[Curve, Ranking, Float[Tensor, " d_model"]]:
    """The curve, the greedy and random orders of the pool, and the target."""
    model, tokenizer = load(model_cfg, device)
    pad_id = tokenizer.pad_token_id
    harmful = capture(model, prompt_rows(tokenizer, train.harmful), pad_id, site, batch_size)
    harmless = capture(model, prompt_rows(tokenizer, train.harmless), pad_id, site, batch_size)
    read = NeuronRead.of(model, site)
    W: dict[Kind, Tensor] = {kind: writer_weights(model, kind, site.layer + 1) for kind in KINDS}
    del model
    gc.collect()
    torch.cuda.empty_cache()

    target = harmful.resid_mid.mean(0) - harmless.resid_mid.mean(0)
    shift = pool_shift(harmful, harmless, site)
    parts = flat_parts(W, shift, device)
    del W
    order, rebuilt = greedy(parts, target.float().to(device), steps)
    random = torch.randperm(parts.shape[1], generator=torch.Generator().manual_seed(seed))[: len(order)]
    top_inputs = cumulative_inputs(parts, order.tolist())
    recompute = torch.cat([read.activation(c.resid_mid) - c.neuron(site) for c in (harmful, harmless)])
    means = {name: c.resid_mid.mean(0, keepdim=True) for name, c in (("harmful", harmful), ("harmless", harmless))}
    curve = Curve(
        site=site,
        top=read.activation(top_inputs).tolist(),
        random=read.activation(cumulative_inputs(parts, random.tolist())).tolist(),
        rebuilt=rebuilt.tolist(),
        cosine_with_target=F.cosine_similarity(top_inputs, target[None], dim=1).tolist(),
        reference={
            "harmful": float(harmful.neuron(site).mean()),
            "harmless": float(harmless.neuron(site).mean()),
            "target": float(read.activation(target[None])),
            **{f"{name}_mean_input": float(read.activation(x)) for name, x in means.items()},
        },
        recompute_error=float(recompute.abs().max()),
    )
    ranking = Ranking(
        greedy=[unit_at(i, shift) for i in order.tolist()],
        rebuilt=rebuilt.tolist(),
        random=[unit_at(i, shift) for i in random.tolist()],
    )
    return curve, ranking, target
