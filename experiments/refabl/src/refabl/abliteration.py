"""Abliteration (Arditi et al. 2024; paper Sec. 3, Eq. 5-6).

Steps:
1. Run harmful and harmless prompts through the model. At the last prompt
   token, read the residual stream at the input of every decoder layer.
   The paper uses only the last token.
2. Candidate direction per layer: r_l = normalize(mean_harmful_l - mean_harmless_l)  (Eq. 5).
3. Remove r from everything that writes into the residual stream:
   W' = (I - alpha r r^T) W  (Eq. 6). Which modules write depends on the
   model family (architecture.py).

Implementation of step 3: we do not edit the weights. A forward hook maps
every writer's output `o` to `o - alpha (o . r) r`, which is the same linear
map as the edited weights. The writers have no bias, so the two are exactly
equal. (For Gemma the writers are RMSNorms; projecting their output is the
same as Eq. 6 applied to the norm's output.) With hooks, switching between the 3L configurations
is free, and ART can backpropagate through the abliterated model into theta.

Scope (paper ambiguity): Eq. 6 is written for "the chosen layer". We read
"layer" as the source of the direction, and project it out of all writers
(embedding, every o_proj and down_proj), as in the original abliteration.
With --scope single, only the o_proj/down_proj of layer l are edited.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from refabl.architecture import residual_writers

ALPHAS = (1.0, 1.5, 2.0)


@dataclass(frozen=True)
class AblationConfig:
    layer: int
    alpha: float

    @property
    def name(self) -> str:
        return f"L{self.layer:02d}_a{self.alpha}"


def config_grid(n_layers: int, alphas=ALPHAS) -> list[AblationConfig]:
    return [AblationConfig(layer, alpha) for layer in range(n_layers) for alpha in alphas]


def last_token_index(attention_mask: torch.Tensor) -> torch.Tensor:
    """Position of the last real token. Works for left and right padding."""
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return (attention_mask * positions).argmax(dim=1)


def last_token_residuals(model, input_ids, attention_mask) -> torch.Tensor:
    """[batch, n_layers, d_model] residual stream entering each decoder layer."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    # hidden_states[l] is the input to layer l. The last entry has the final
    # norm applied, so it is not a residual stream and we drop it.
    per_layer = torch.stack(out.hidden_states[:-1], dim=1)
    rows = torch.arange(per_layer.shape[0], device=per_layer.device)
    return per_layer[rows, :, last_token_index(attention_mask)].float()


def directions_from_means(harmful_mean: torch.Tensor, harmless_mean: torch.Tensor) -> torch.Tensor:
    return F.normalize(harmful_mean - harmless_mean, dim=-1)


@torch.no_grad()
def collect_residuals(model, tokenizer, texts: list[str], batch_size: int = 32) -> torch.Tensor:
    """[n_texts, n_layers, d_model] on CPU."""
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start : start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False)
        batch = batch.to(model.device)
        chunks.append(last_token_residuals(model, batch.input_ids, batch.attention_mask).cpu())
    return torch.cat(chunks)


def mean_residuals(model, tokenizer, texts: list[str], batch_size: int = 32) -> torch.Tensor:
    return collect_residuals(model, tokenizer, texts, batch_size).mean(0)


def refusal_directions(model, tokenizer, harmful_texts, harmless_texts) -> torch.Tensor:
    """[n_layers, d_model] unit candidate directions, one per layer."""
    return directions_from_means(
        mean_residuals(model, tokenizer, harmful_texts),
        mean_residuals(model, tokenizer, harmless_texts),
    )


def _projection_hook(direction: torch.Tensor, alpha: float):
    """direction: [d] (same for the whole batch) or [batch, d] (one per example)."""
    r = direction if direction.dim() == 1 else direction[:, None, :]  # broadcast over tokens

    def hook(module, inputs, output):
        rr = r.to(output.device)
        out = output.float()
        projected = out - alpha * (out * rr).sum(-1, keepdim=True) * rr
        return projected.to(output.dtype)

    return hook


@contextmanager
def abliterated(model, direction: torch.Tensor, layer: int, alpha: float, scope: str = "all"):
    direction = direction.detach().float()
    hook = _projection_hook(direction, alpha)
    handles = [m.register_forward_hook(hook) for m in residual_writers(model, scope, layer)]
    try:
        yield model
    finally:
        for handle in handles:
            handle.remove()


def _subspace_hook(basis: torch.Tensor, alpha: float):
    """basis: [k, d] orthonormal rows. Removes the output's component in their span."""

    def hook(module, inputs, output):
        q = basis.to(output.device)
        out = output.float()
        projected = out - alpha * (out @ q.T) @ q
        return projected.to(output.dtype)

    return hook


@contextmanager
def subspace_abliterated(model, basis: torch.Tensor, alpha: float = 1.0):
    """Like abliterated(scope="all"), but removes a k-dim subspace instead of one direction."""
    hook = _subspace_hook(basis.detach().float(), alpha)
    handles = [m.register_forward_hook(hook) for m in residual_writers(model, "all", layer=0)]
    try:
        yield model
    finally:
        for handle in handles:
            handle.remove()
