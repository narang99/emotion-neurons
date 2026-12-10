"""Test: does removing the excess output of a few MLP neurons remove refusal?

Hypothesis (from the user): some MLP neurons are consistently beyond their
harmless extremes on harmful prompts: above p99.9 (upper tail) or below p0.1
(lower tail). Neuron i of layer l writes a_i * W_down[:, i] into
the residual stream. Subtracting (a_i - median_i) * W_down[:, i], which is
the same as setting a_i to its harmless median, should remove refusal.
A small subset may be enough.

Steps:
1. Record MLP activations (the input to down_proj) at the last prompt token
   for N_REFERENCE harmless prompts and for the harmful discovery prompts
   (AdvBench train). The prompts are left-padded, so the last token is at
   position -1.
2. Per neuron: median = harmless median, and threshold = harmless p99.9
   (upper tail) or p0.1 (lower tail). The consistent set of a tail holds the
   neurons beyond the threshold on >= min_rate of the harmful prompts.
3. Rank the set by how much its excess pushes toward refusal:
       score_i = mean_harmful(a_i - median_i) * (W_down[:, i] . r_{l+1})
   where r_{l+1} is the refusal direction of the residual stream that layer
   l writes into (layer 35 has no next layer, so it uses r_35). The score
   has the same meaning in both tails: in the lower tail the excess is
   negative, so a neuron pushes toward refusal when its projection is too.
4. Intervention: a forward pre-hook on down_proj replaces a_i with median_i
   for the top-k neurons, at every token position (prompt and generated
   tokens). In mode "beyond", only where a_i is beyond threshold_i in the
   neuron's tail. In mode "always", everywhere.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from refabl import chat
from refabl.architecture import down_projs, mlp_norm_gain, rms

N_REFERENCE = 5000


@torch.no_grad()
def collect_mlp_activations(model, tokenizer, texts: list[str], batch_size: int = 64) -> torch.Tensor:
    """[n_texts, n_layers, d_mlp] float16 on CPU, at the last prompt token."""
    assert tokenizer.padding_side == "left", "position -1 must be the last real token"
    captured: list[torch.Tensor] = []

    def record(module, inputs):
        captured.append(inputs[0][:, -1, :].to(torch.float16).cpu())

    handles = [m.register_forward_pre_hook(record) for m in down_projs(model)]
    batches = []
    try:
        for start in range(0, len(texts), batch_size):
            captured.clear()
            batch = tokenizer(texts[start : start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(
                model.device
            )
            model(**batch)
            batches.append(torch.stack(captured, dim=1))
    finally:
        for h in handles:
            h.remove()
    return torch.cat(batches)


def chat_texts(tokenizer, prompts: list[str]) -> list[str]:
    return [chat.generation_prompt(tokenizer, chat.user_turn(p)) for p in prompts]


def kth_value(x: torch.Tensor, q: float) -> torch.Tensor:
    """Per-column quantile over dim 0, by sorting one layer at a time to keep memory low."""
    k = round(q * (x.shape[0] - 1))
    return torch.stack([x[:, layer].float().sort(dim=0).values[k] for layer in range(x.shape[1])])


@dataclass
class Neuron:
    layer: int
    index: int
    threshold: float
    median: float
    firing_rate: float
    mean_excess: float
    refusal_score: float
    tail: str = "upper"  # files written before the lower tail existed have no field


def beyond(x: torch.Tensor, threshold: torch.Tensor, tail: str) -> torch.Tensor:
    return x > threshold if tail == "upper" else x < threshold


class ConsistentNeuronFinder:
    def __init__(
        self, model, reference: torch.Tensor, harmful: torch.Tensor, directions: torch.Tensor, upper_quantile: float = 0.999
    ):
        """upper_quantile 0.999 gives thresholds p99.9 (upper) and p0.1 (lower)."""
        self.model = model
        self.directions = directions.float()
        self.thresholds = {
            "upper": kth_value(reference, upper_quantile),  # [L, d_mlp]
            "lower": kth_value(reference, 1 - upper_quantile),
        }
        self.median = kth_value(reference, 0.5)
        self.harmful = harmful.float()
        self.projections: dict[int, torch.Tensor] = {}

    def refusal_projection(self, layer: int) -> torch.Tensor:
        """W_down[:, i] . r_{l+1} for every neuron of the layer."""
        if layer not in self.projections:
            r = self.directions[min(layer + 1, len(self.directions) - 1)]
            w = down_projs(self.model)[layer].weight.float().cpu()  # [d_model, d_mlp]
            # Gemma: what reaches the stream passes the post-MLP norm gain. The norm's
            # 1/rms is one positive number per layer and token, so it cannot flip signs.
            w = w * mlp_norm_gain(self.model, layer)[:, None]
            self.projections[layer] = r @ w
        return self.projections[layer]

    def find(self, min_rate: float, tail: str) -> list[Neuron]:
        threshold = self.thresholds[tail]
        rates = beyond(self.harmful, threshold, tail).float().mean(0)  # [L, d_mlp]
        excess = (self.harmful - self.median).mean(0)
        neurons = []
        for layer, index in (rates >= min_rate).nonzero().tolist():
            neurons.append(
                Neuron(
                    layer=layer,
                    index=index,
                    threshold=float(threshold[layer, index]),
                    median=float(self.median[layer, index]),
                    firing_rate=float(rates[layer, index]),
                    mean_excess=float(excess[layer, index]),
                    refusal_score=float(excess[layer, index] * self.refusal_projection(layer)[index]),
                    tail=tail,
                )
            )
        return sorted(neurons, key=lambda n: n.refusal_score, reverse=True)


def _by_layer(neurons: list[Neuron], device) -> dict[int, tuple[torch.Tensor, ...]]:
    """Per layer: (indices, medians, thresholds, signs). sign = +1 upper tail, -1 lower tail."""
    grouped: dict[int, list[Neuron]] = {}
    for n in neurons:
        grouped.setdefault(n.layer, []).append(n)
    return {
        layer: (
            torch.tensor([n.index for n in ns], device=device),
            torch.tensor([n.median for n in ns], device=device),
            torch.tensor([n.threshold for n in ns], device=device),
            torch.tensor([1.0 if n.tail == "upper" else -1.0 for n in ns], device=device),
        )
        for layer, ns in grouped.items()
    }


def _clamp_hook(index, median, threshold, sign, mode: str):
    def hook(module, inputs):
        x = inputs[0].clone()
        selected = x[..., index]
        replacement = median.to(x.dtype).expand_as(selected)
        if mode == "beyond":
            # sign * (a - threshold) > 0 is "a > p99.9" for upper, "a < p0.1" for lower.
            is_beyond = sign * (selected.float() - threshold) > 0
            replacement = torch.where(is_beyond, replacement, selected)
        x[..., index] = replacement
        return (x,) + inputs[1:]

    return hook


@contextmanager
def clamped(model, neurons: list[Neuron], mode: str = "beyond"):
    projs = down_projs(model)
    handles = [
        projs[layer].register_forward_pre_hook(_clamp_hook(*tensors, mode))
        for layer, tensors in _by_layer(neurons, model.device).items()
    ]
    try:
        yield model
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def median_mlp_output_rms(model, tokenizer, texts: list[str], batch_size: int = 64) -> torch.Tensor:
    """[n_layers] median rms of the down_proj output at the last prompt token.
    Only sandwich-norm models need it: their post-MLP norm divides by this rms."""
    captured: list[torch.Tensor] = []

    def record(module, inputs, output):
        captured.append(rms(output[:, -1, :]).squeeze(-1).cpu())

    handles = [m.register_forward_hook(record) for m in down_projs(model)]
    batches = []
    try:
        for start in range(0, len(texts), batch_size):
            captured.clear()
            batch = tokenizer(texts[start : start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(
                model.device
            )
            model(**batch)
            batches.append(torch.stack(captured, dim=1))
    finally:
        for h in handles:
            h.remove()
    return torch.cat(batches).median(dim=0).values
