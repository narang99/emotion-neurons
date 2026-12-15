"""Does an MLP neuron fire differently because of its own input weights, or because of the signal that reaches it?

- A neuron's activation is `silu(gate · x) * (up · x)`, where x is the MLP's input after its layer norm.
- So the x of one version of the model can be read with the gate and up rows of another version.
"""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor
from transformers import PreTrainedModel

from .batching import at_from_end, batches
from .direction import Site
from .medians import UnitKey
from .model import decoder_layers

Signals = dict[int, Float[Tensor, "prompt d_model"]]
"""Per layer, the MLP's input at the site token of every prompt."""
Readers = dict[UnitKey, tuple[Float[Tensor, " d_model"], Float[Tensor, " d_model"]]]
"""Each neuron's gate and up rows."""


@torch.no_grad()
def mlp_signals(
    model: PreTrainedModel, rows: list[list[int]], pad_id: int, site: Site, layers: Iterable[int], batch_size: int
) -> Signals:
    seen: dict[int, Tensor] = {}
    found: dict[int, list[Tensor]] = {layer: [] for layer in layers}

    def store(layer: int):
        return lambda _module, args: seen.__setitem__(layer, args[0])

    handles = [decoder_layers(model)[layer].mlp.register_forward_pre_hook(store(layer)) for layer in found]
    try:
        for batch in batches(rows, pad_id, batch_size, model.device):
            model.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
            for layer, parts in found.items():
                parts.append(at_from_end(seen[layer], batch.attention_mask, site.from_end).float().cpu())
    finally:
        for handle in handles:
            handle.remove()
    return {layer: torch.cat(parts) for layer, parts in found.items()}


def readers(model: PreTrainedModel, units: Iterable[UnitKey]) -> Readers:
    def row(layer: int, name: str, index: int) -> Tensor:
        return getattr(decoder_layers(model)[layer].mlp, name).weight[index].detach().float().cpu()

    return {u: (row(u[1], "gate_proj", u[2]), row(u[1], "up_proj", u[2])) for u in units}


def mean_activation(signals: Signals, weights: Readers, unit: UnitKey) -> float:
    gate, up = weights[unit]
    x = signals[unit[1]]
    return float((F.silu(x @ gate) * (x @ up)).double().mean())
