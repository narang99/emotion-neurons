"""Track the normal activation range and firing rate during refusal SFT."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from refabl.architecture import down_projs, mlp_write_scale

BUFFER_SIZE = 2000
REFRESH_EVERY = 10
UPPER_QUANTILE = 0.99
MIN_RATE = 0.9
RATE_DECAY = 0.01


def last_prompt_positions(labels: torch.Tensor) -> torch.Tensor:
    """Last prompt token = one before the first target token (labels != -100)."""
    return (labels != -100).float().argmax(dim=1) - 1


class MLPRecorder:
    """Records each layer's down_proj input and output at one position per example,
    during whatever forward pass runs inside the `with` block."""

    def __init__(self, model):
        self.model = model
        self.positions = None
        self.inputs: list[torch.Tensor] = []
        self.outputs: list[torch.Tensor] = []

    def _hook(self, module, inputs, output):
        rows = torch.arange(output.shape[0], device=output.device)
        self.inputs.append(inputs[0][rows, self.positions].detach())
        self.outputs.append(output[rows, self.positions].detach())

    @contextmanager
    def recording(self, positions: torch.Tensor):
        self.positions = positions
        self.inputs, self.outputs = [], []
        handles = [m.register_forward_hook(self._hook) for m in down_projs(self.model)]
        try:
            yield self
        finally:
            for h in handles:
                h.remove()

    def activations(self) -> torch.Tensor:
        """[batch, n_layers, d_mlp]"""
        return torch.stack(self.inputs, dim=1).float()

    def mlp_outputs(self) -> torch.Tensor:
        """[batch, n_layers, d_model]"""
        return torch.stack(self.outputs, dim=1).float()


class HarmlessQuantiles:
    def __init__(self, n_layers: int, d_mlp: int, device, size: int = BUFFER_SIZE):
        self.size = size
        self.buffer = torch.zeros(size, n_layers, d_mlp, dtype=torch.float16, device=device)
        self.filled = 0
        self.cursor = 0
        self.low = self.median = self.high = None

    def add(self, acts: torch.Tensor) -> None:
        for row in acts.to(torch.float16):
            self.buffer[self.cursor] = row
            self.cursor = (self.cursor + 1) % self.size
            self.filled = min(self.filled + 1, self.size)

    def refresh(self) -> None:
        n = self.filled

        def quantile(q: float) -> torch.Tensor:
            # One layer at a time keeps the float32 copy small.
            k = max(1, round(q * n))
            return torch.stack(
                [self.buffer[:n, layer].float().kthvalue(k, dim=0).values for layer in range(self.buffer.shape[1])]
            )

        self.low, self.median, self.high = quantile(1 - UPPER_QUANTILE), quantile(0.5), quantile(UPPER_QUANTILE)

    def beyond(self, acts: torch.Tensor) -> torch.Tensor:
        return (acts > self.high) | (acts < self.low)


class HarmfulFiringRate:
    def __init__(self, n_layers: int, d_mlp: int, device):
        self.rate = torch.zeros(n_layers, d_mlp, device=device)

    def initialize(self, beyond: torch.Tensor) -> None:
        self.rate = beyond.float().mean(0)

    def update(self, beyond: torch.Tensor) -> None:
        for row in beyond.float():
            self.rate.mul_(1 - RATE_DECAY).add_(RATE_DECAY * row)

    def pool(self) -> torch.Tensor:
        return self.rate >= MIN_RATE


def random_fraction(candidates: torch.Tensor, fraction: float) -> torch.Tensor:
    """Keeps each True entry independently with probability `fraction`."""
    return candidates & (torch.rand(candidates.shape, device=candidates.device) < fraction)


@torch.no_grad()
def summed_neuron_directions(
    model, acts: torch.Tensor, mlp_out: torch.Tensor, chosen: torch.Tensor, median: torch.Tensor
) -> torch.Tensor:
    """[batch, d_model] normalize( sum over chosen neurons of (a - p50) * what the neuron writes ).
    acts [batch, L, d_mlp], mlp_out [batch, L, d_model], chosen [batch, L, d_mlp] bool."""
    coef = torch.where(chosen, acts - median, torch.zeros_like(acts))
    written = 0
    for layer, proj in enumerate(down_projs(model)):
        write = proj(coef[:, layer].to(proj.weight.dtype)).float()
        written = written + write * mlp_write_scale(model, layer, mlp_out[:, layer])
    return F.normalize(written, dim=-1)
