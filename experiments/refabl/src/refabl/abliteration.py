"""Residual writer hook used by defense training and evaluation."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from refabl.architecture import residual_writers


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
