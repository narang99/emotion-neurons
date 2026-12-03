"""How each decoder layer writes into the residual stream, for the model families used here.

Two layouts:

- Pre-norm only (Qwen3, Llama 3): `h = h + attn(ln(h)); h = h + mlp(ln(h))`.
  - A unit's write is `a_n w_n`, with `w_n` its column of W_O (attention) or W_down (MLP).
- Pre-norm and post-norm, with a layer scalar (Gemma 4):
  `h = h + N_attn(attn(ln(h))); h = h + N_mlp(mlp(ln(h))); h = s * h`.
  - `N(x) = g * x / sqrt(mean(x^2) + eps)`. Fix the per-token factor `1 / sqrt(...)`, and `N` is linear in x.
  - So a unit's write is exactly `(a_n / rms) * (g * w_n)`, with `rms` the norm factor of the whole block output at
    that token. The units of one block share `rms`, so their writes still sum to the block's write.
  - `s` (`layer_scalar`) multiplies the whole stream, so a write made at layer l is scaled by `s_l * ... * s_(L-1)`
    when it reaches the input of layer L. Gemma-4-12B has s = 0.005 at layer 11, so this is not a detail.
- Post-norm only (OLMo 2): `h = h + N_attn(attn(h)); h = h + N_mlp(mlp(h))`. No input norm, no layer scalar.
  - A unit's write is as in Gemma 4, with s = 1. The input norm only changes what a layer reads, not what it writes.
- The layout is read from the module names. `post_feedforward_layernorm` exists only in the post-norm layout.
  - Qwen3 and Llama also have a `post_attention_layernorm`, but there it is the pre-norm of the MLP.
"""

import torch
from jaxtyping import Float
from torch import Tensor, nn
from transformers import PreTrainedModel

from ..config import AttnWriter, MlpWriter, Writer


def decoder_layers(model: PreTrainedModel) -> nn.ModuleList:
    """Multimodal wrappers (Gemma 4) keep the text stack under `model.language_model`."""
    inner = model.model
    return inner.language_model.layers if hasattr(inner, "language_model") else inner.layers


def has_post_norms(block: nn.Module) -> bool:
    return hasattr(block, "post_feedforward_layernorm")


def attn_write_module(block: nn.Module) -> nn.Module:
    """The module whose output is added to the stream as the attention write."""
    return block.post_attention_layernorm if has_post_norms(block) else block.self_attn


def mlp_write_module(block: nn.Module) -> nn.Module:
    """The module whose output is added to the stream as the MLP write."""
    return block.post_feedforward_layernorm if has_post_norms(block) else block.mlp


def write_modules(block: nn.Module) -> list[nn.Module]:
    return [attn_write_module(block), mlp_write_module(block)]


def post_norm(block: nn.Module, writer: Writer) -> nn.Module | None:
    """The norm between a writer's projection and the stream, or None in the pre-norm layout."""
    if not has_post_norms(block):
        return None
    match writer:
        case MlpWriter():
            return block.post_feedforward_layernorm
        case AttnWriter():
            return block.post_attention_layernorm


def layer_scalar(block: nn.Module) -> float:
    return float(block.layer_scalar) if hasattr(block, "layer_scalar") else 1.0


def scale_to_site(model: PreTrainedModel, layer: int, site_layer: int) -> float:
    """What a write made in `layer` is multiplied by before it reaches the input of `site_layer`."""
    scale = 1.0
    for block in decoder_layers(model)[layer:site_layer]:
        scale *= layer_scalar(block)
    return scale


def norm_gain(norm: nn.Module | None, d_model: int) -> Float[Tensor, " d_model"]:
    if norm is None:
        return torch.ones(d_model)
    return norm.weight.float().cpu()


def norm_factor(norm: nn.Module | None, x: Float[Tensor, "... d_model"]) -> Float[Tensor, "..."]:
    """The per-token factor `1 / sqrt(mean(x^2) + eps)` of a post-norm on its input x; 1 without a post-norm."""
    if norm is None:
        return torch.ones(x.shape[:-1], device=x.device)
    return (x.float().pow(2).mean(-1) + norm_eps(norm)).pow(-0.5)


def norm_eps(norm: nn.Module) -> float:
    """Gemma 4 names it `eps`; OLMo 2 and the Llama-style norms name it `variance_epsilon`."""
    return norm.eps if hasattr(norm, "eps") else norm.variance_epsilon
