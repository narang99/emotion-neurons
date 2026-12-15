"""Pruned models, stored as the original model and a mask file.

- A mask file has one bit per weight of every pruned matrix, 1 = kept. `experiments/qwen-wanda/prune.py` writes it.
- Wanda only sets weights to zero, so the pruned model is the original one with the other weights at zero.
"""

from pathlib import Path

import numpy as np
import torch
from jaxtyping import Bool
from safetensors import safe_open
from torch import Tensor, nn

Mask = Bool[Tensor, "row column"]


class Masks:
    """The masks of one pruned model, read from its file one weight at a time."""

    def __init__(self, path: Path) -> None:
        self.file = safe_open(path, "np")
        self.names = set(self.file.keys())

    def kept(self, name: str, weight: Tensor) -> Mask:
        """The mask of the weight called `name`, e.g. `model.layers.21.mlp.down_proj.weight`."""
        bits = self.file.get_tensor(name)
        return torch.from_numpy(np.unpackbits(bits, axis=1, count=weight.shape[1])).bool()


def weight_names(model: nn.Module) -> dict[nn.Module, str]:
    return {module: f"{name}.weight" for name, module in model.named_modules() if isinstance(module, nn.Linear)}


@torch.no_grad()
def prune(model: nn.Module, masks: Masks) -> None:
    """Turns the original model into the pruned one, in place."""
    left = set(masks.names)
    for module, name in weight_names(model).items():
        if name in masks.names:
            module.weight *= masks.kept(name, module.weight).to(module.weight.device)
            left.remove(name)
    assert not left, f"masks without a weight: {sorted(left)[:3]}"
