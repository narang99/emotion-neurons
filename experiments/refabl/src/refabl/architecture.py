"""Model-family details for abliteration and neuron contributions.

Pre-norm models (Qwen3, Llama 3):
    h = h + o_proj(attn(norm(h)));   h = h + down_proj(mlp(norm(h)))
Sandwich-norm models (Gemma 3):
    h = h + post_attention_layernorm(o_proj(...))
    h = h + post_feedforward_layernorm(down_proj(...))
We detect the sandwich layout by post_feedforward_layernorm, which only Gemma
has. (Llama also has a post_attention_layernorm, but there it is the norm
*before* the MLP.)

Abliteration writers: embedding, o_proj, down_proj, for every family. This
is the paper's Eq. 6 (edit W_O and W_down). For Gemma it is applied *before*
the post-norms, so it does not remove r from the residual stream exactly.
We tested removing r after the post-norms (the true residual writes): it
breaks Gemma3-1B into garbage at every layer, because r carries 10-20% of
the attention-output norm at every token. The paper's convention gives
coherent compliance at layers 12-18.

MLP neuron contribution to the residual stream:
- pre-norm: a_i * W_down[:, i] (linear).
- sandwich: RMSNorm(W_down a) = (1 + w) * (W_down a) / rms(W_down a). We use the
  first-order term: neuron i adds (1 + w) * a_i * W_down[:, i] / rms, where rms
  is that of the actual MLP output at that token. It ignores the small change
  in rms that one neuron causes.
"""

import re

import torch

_WRITER = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:self_attn\.o_proj|mlp\.down_proj)$")


def decoder_layers(model):
    return model.get_decoder().layers


def has_sandwich_norm(model) -> bool:
    return hasattr(decoder_layers(model)[0], "post_feedforward_layernorm")


def residual_writers(model, scope: str, layer: int) -> list[torch.nn.Module]:
    """scope "all": every writer; "single": only the writers of `layer`."""
    writers = []
    for name, module in model.named_modules():
        match = _WRITER.search(name)
        if match and (scope == "all" or int(match.group(1)) == layer):
            writers.append(module)
    if scope == "all":
        writers.append(model.get_input_embeddings())
    return writers


def down_projs(model) -> list[torch.nn.Module]:
    return [layer.mlp.down_proj for layer in decoder_layers(model)]


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x.float().pow(2).mean(-1, keepdim=True).add(eps).sqrt()


def mlp_norm_gain(model, layer: int) -> torch.Tensor:
    """[d_model] elementwise gain of the post-MLP norm; ones for pre-norm models."""
    if not has_sandwich_norm(model):
        return torch.ones(model.config.hidden_size)
    return 1.0 + decoder_layers(model)[layer].post_feedforward_layernorm.weight.detach().float().cpu()


def mlp_write_scale(model, layer: int, mlp_output: torch.Tensor) -> torch.Tensor:
    """Factor that turns down_proj output into what reaches the residual stream.
    mlp_output: [batch, d_model] the actual down_proj output (sets the rms).
    Returns [batch, d_model] (sandwich) or [1] (pre-norm)."""
    if not has_sandwich_norm(model):
        return torch.ones(1, device=mlp_output.device)
    return mlp_norm_gain(model, layer).to(mlp_output.device) / rms(mlp_output)
