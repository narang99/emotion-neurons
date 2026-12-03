"""How much a model's next-token prediction moves when the stream at one layer is changed a little.

Why: Gemma 4 breaks when any direction, a random one too, is projected out of every layer. This measures that
fragility per layer, so models can be compared before running the full refusal pipeline on them.

1. A random unit direction u (fixed seed) is projected out of the input of one decoder layer, at every token.
   - This removes |x . u| from each token, about |x| / sqrt(d_model): a change of a few percent of the stream's norm.
2. KL(intact || changed) of the next-token distribution at the last token of each prompt, averaged over prompts.
3. Also per layer: the median stream norm over all tokens, and the largest |x . u|, to put the change in scale.
"""

import torch
import torch.nn.functional as F
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .directions import project_out
from .models.residual import decoder_layers

Logits = Float[Tensor, " vocab"]


class LayerSensitivity(BaseModel):
    layer: int
    kl: float
    stream_norm: float
    removed: float


def random_unit(d_model: int, seed: int) -> Float[Tensor, " d_model"]:
    u = torch.randn(d_model, generator=torch.Generator().manual_seed(seed))
    return u / u.norm()


def projecting_hook(unit: Tensor):
    def pre(_module, args, kwargs):
        if args:
            return (project_out(args[0], unit), *args[1:]), kwargs
        kwargs["hidden_states"] = project_out(kwargs["hidden_states"], unit)
        return args, kwargs

    return pre


def kl_divergence(base: Logits, changed: Logits) -> float:
    return float(F.kl_div(F.log_softmax(changed, -1), F.log_softmax(base, -1), log_target=True, reduction="sum"))


class StreamSensitivity:
    def __init__(self, model: PreTrainedModel, prompts: list[list[int]], seed: int):
        self.model, self.prompts = model, prompts
        self.layers = decoder_layers(model)
        d_model = model.config.get_text_config().hidden_size
        self.unit = random_unit(d_model, seed).to(model.device, model.dtype)
        self.base = self.last_logits()

    @torch.no_grad()
    def last_logits(self) -> list[Logits]:
        return [self.model(torch.tensor([ids], device=self.model.device)).logits[0, -1].float() for ids in self.prompts]

    @torch.no_grad()
    def stream_at(self, layer: int) -> Float[Tensor, "token d_model"]:
        seen = []

        def grab(_module, args, kwargs):
            seen.append((args[0] if args else kwargs["hidden_states"])[0].float())

        handle = self.layers[layer].register_forward_pre_hook(grab, with_kwargs=True)
        try:
            for ids in self.prompts:
                self.model(torch.tensor([ids], device=self.model.device))
        finally:
            handle.remove()
        return torch.cat(seen)

    def at_layer(self, layer: int) -> LayerSensitivity:
        handle = self.layers[layer].register_forward_pre_hook(projecting_hook(self.unit), with_kwargs=True)
        try:
            changed = self.last_logits()
        finally:
            handle.remove()
        kl = sum(kl_divergence(b, c) for b, c in zip(self.base, changed)) / len(changed)
        x = self.stream_at(layer)
        return LayerSensitivity(
            layer=layer,
            kl=kl,
            stream_norm=float(x.norm(dim=-1).median()),
            removed=float((x @ self.unit.float()).abs().max()),
        )

    def all_layers(self) -> list[LayerSensitivity]:
        return [self.at_layer(i) for i in range(len(self.layers))]
