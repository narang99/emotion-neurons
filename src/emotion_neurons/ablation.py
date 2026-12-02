"""Ablation of MLP neurons or attention writers: units set to a fixed value (a band mean or a median) at chosen tokens.

- Band: at every token, a neuron of an ablated layer whose value lies strictly between its low and high pole
  (e.g. p3 and p97 over general text, `poles`) gets a fixed replacement value instead. Only the tails stay.
  - The replacement is a stored tensor of the poles run: its mean over that text by default, or a quantile such as `p50`.
- Random control: at every token, as many neurons as the band ablates there, chosen uniformly at random, get their
  replacement values. The count comes from the band test on this run's own activations.
- Positions (`Ablation.positions`): every position may be ablated, or the first ones of each row stay intact.
  - The rule is applied before the random draw, so the control spares the same positions.
- The hook replaces the input of each ablated layer's writer projection (`models.writer_projection`): `down_proj`
  for MLP neurons, `o_proj` for attention writers. The change reaches the residual stream through that projection.
- Every layer's hook sees the activations that the ablations before it produce, as in the Goodfire paper.
- Set ablation (`SetAblation`): chosen neurons are set to fixed values (e.g. their band means or medians), at every
  position or only at the last prompt token.
- The loss and KL sweeps of the Goodfire replication are on the `archive` branch.
"""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Literal, NamedTuple

import torch
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor
from transformers import PreTrainedModel

from .config import AllPositions, MlpWriter, PositionsConfig, SkipFirst, Writer
from .models import ModelAdapter, writer_projection
from .models.hooks import hooks
from .pool import Block, offsets, split_by_block, writer_of

Neurons = Float[Tensor, "batch seq neuron"]
NeuronMask = Bool[Tensor, "batch seq neuron"]


class Poles(NamedTuple):
    layers: list[int]
    low: Float[Tensor, "layer neuron"]
    high: Float[Tensor, "layer neuron"]
    replacement: Float[Tensor, "layer neuron"]

    def row(self, layer: int) -> int:
        assert layer in self.layers, f"no poles for layer {layer}; the thresholds file has {self.layers}"
        return self.layers.index(layer)


def load_poles(path: Path, low: str, high: str, device: str | torch.device, replacement: str = "mean") -> Poles:
    t = load_file(str(path), device=str(device))
    return Poles(layers=t["layers"].tolist(), low=t[low], high=t[high], replacement=t[replacement])


def band_mask(a: Neurons, low: Float[Tensor, " neuron"], high: Float[Tensor, " neuron"]) -> NeuronMask:
    return (a > low) & (a < high)


def random_mask_like(mask: NeuronMask) -> NeuronMask:
    """As many True per token as `mask`, at uniformly random neurons: the k smallest of k random draws."""
    count = mask.sum(-1, keepdim=True)
    draws = torch.rand(mask.shape, device=mask.device)
    kth = draws.sort(-1).values.gather(-1, (count - 1).clamp(min=0))
    return (draws <= kth) & (count > 0)


def ablated_positions(positions: PositionsConfig, seq: int, device: torch.device) -> Bool[Tensor, " seq"]:
    """Rows are right padded (`batching.batches`), so index i is the i-th token of every row."""
    match positions:
        case AllPositions():
            return torch.ones(seq, dtype=torch.bool, device=device)
        case SkipFirst(count=count):
            return torch.arange(seq, device=device) >= count


class MeanAblation:
    """The hooks of one ablation, and the share of cells they ablated at real tokens."""

    def __init__(
        self,
        poles: Poles,
        kind: Literal["band", "random"],
        layers: list[int],
        positions: PositionsConfig = AllPositions(),
        writer: Writer = MlpWriter(),
    ):
        self.poles = poles
        self.writer = writer
        self.kind = kind
        self.layers = layers
        self.positions = positions
        self.tokens: Bool[Tensor, "batch seq"] | None = None
        self.ablated = {layer: 0 for layer in layers}
        self.cells = {layer: 0 for layer in layers}

    def mask(self, a: Neurons, layer: int) -> NeuronMask:
        row = self.poles.row(layer)
        allowed = ablated_positions(self.positions, a.shape[1], a.device)
        # Rows of narrower layers are NaN padded (scripts/poles.py); a NaN bound never holds, but the width must match.
        width = a.shape[-1]
        mask = band_mask(a, self.poles.low[row, :width], self.poles.high[row, :width]) & allowed[:, None]
        return random_mask_like(mask) if self.kind == "random" else mask

    def replace(self, layer: int):
        replacement = self.poles.replacement[self.poles.row(layer)]

        def hook(_module, args):
            a = args[0]
            assert isinstance(self.positions, AllPositions) or self.counting(a), (
                "positions are counted from the start of a full pass; a cached generation step would skip the wrong ones"
            )
            mask = self.mask(a, layer)
            self.count(layer, mask)
            return (torch.where(mask, replacement[: a.shape[-1]].to(a.dtype), a),)

        return hook

    def counting(self, a: Neurons) -> bool:
        """True while `tokens` holds the attention mask of this full pass; e.g. `model.generate` steps are not counted."""
        return self.tokens is not None and self.tokens.shape == a.shape[:-1]

    def count(self, layer: int, mask: NeuronMask) -> None:
        if not self.counting(mask):
            return
        self.ablated[layer] += (mask & self.tokens[..., None]).sum()
        self.cells[layer] += self.tokens.sum() * mask.shape[-1]

    def reset_counts(self) -> None:
        self.ablated = {layer: 0 for layer in self.layers}
        self.cells = {layer: 0 for layer in self.layers}

    def ablated_fraction(self) -> dict[int, float]:
        return {layer: float(self.ablated[layer] / self.cells[layer]) for layer in self.layers}

    @contextmanager
    def applied(self, model: PreTrainedModel, adapter: ModelAdapter) -> Iterator[None]:
        handles = [
            writer_projection(adapter, model, self.writer, layer).register_forward_pre_hook(self.replace(layer))
            for layer in self.layers
        ]
        with hooks(handles):
            yield


class StackedAblation:
    """Several ablations applied in the same forward pass, e.g. MLP neurons and attention writers together.

    - Each part keeps its own poles, writer and random draw: a random control matches each writer's band count.
    """

    def __init__(self, parts: list[MeanAblation]):
        self.parts = parts

    @property
    def tokens(self) -> Bool[Tensor, "batch seq"] | None:
        return self.parts[0].tokens

    @tokens.setter
    def tokens(self, value: Bool[Tensor, "batch seq"] | None) -> None:
        for part in self.parts:
            part.tokens = value

    @contextmanager
    def applied(self, model: PreTrainedModel, adapter: ModelAdapter) -> Iterator[None]:
        with ExitStack() as stack:
            for part in self.parts:
                stack.enter_context(part.applied(model, adapter))
            yield


AblateAt = Literal["all", "last_prompt_token"]


def last_true_index(mask: Bool[Tensor, "batch seq"]) -> Int[Tensor, " batch"]:
    """The last position of each row where `mask` is true. Works for left and right padding alike."""
    positions = torch.arange(1, mask.shape[1] + 1, device=mask.device)
    return (positions * mask).argmax(dim=1)


class SetAblation:
    """Chosen units of chosen pool blocks set to fixed values.

    - `at="all"`: at every position, prompt and generated tokens alike.
    - `at="last_prompt_token"`: only at the last token of each prompt (the post-instruction token the direction is
      read at, position -1). The other prompt tokens and every generated token keep their own values.
      - Capture pass (`site_direction.site_activations`): rows are right-padded and `tokens` holds the attention
        mask, so the last real token of each row comes from the mask.
      - Generation (`directions.generate`): rows are left-padded and `tokens` is None, so on the prompt pass every
        prompt ends in the last column.
      - Later generation steps run on the KV cache with one new token each (sequence length 1). They are not ablated.
    """

    def __init__(self, units: dict[Block, Int[Tensor, " k"]], values: dict[Block, Float[Tensor, " k"]], at: AblateAt = "all"):
        self.units = units
        self.values = values
        self.at = at
        self.layers = sorted({block.layer for block in units})
        self.tokens: Bool[Tensor, "batch seq"] | None = None

    def ablated_positions(self, a: Float[Tensor, "batch seq unit"]) -> Bool[Tensor, "batch seq"]:
        batch, seq = a.shape[:2]
        if self.at == "all":
            return torch.ones(batch, seq, dtype=torch.bool, device=a.device)
        chosen = torch.zeros(batch, seq, dtype=torch.bool, device=a.device)
        if seq == 1:
            return chosen  # a cached generation step: a generated token
        if self.tokens is not None and self.tokens.shape == (batch, seq):
            last = last_true_index(self.tokens.to(a.device))
        else:
            last = torch.full((batch,), seq - 1, device=a.device)  # generation pads on the left
        chosen[torch.arange(batch, device=a.device), last] = True
        return chosen

    def replace(self, block: Block):
        idx, value = self.units[block], self.values[block]

        def hook(_module, args):
            a = args[0]
            replaced = a.clone()
            replaced[..., idx.to(a.device)] = value.to(a.device, a.dtype)
            return (torch.where(self.ablated_positions(a)[..., None], replaced, a),)

        return hook

    def ablated_fraction(self) -> dict[int, float]:
        """Per layer: the chosen units over the units of that layer's blocks that have any chosen."""
        blocks = {layer: [b for b in self.units if b.layer == layer] for layer in self.layers}
        return {layer: sum(len(self.units[b]) for b in bs) / sum(b.width for b in bs) for layer, bs in blocks.items()}

    @contextmanager
    def applied(self, model: PreTrainedModel, adapter: ModelAdapter) -> Iterator[None]:
        handles = [
            writer_projection(adapter, model, writer_of(b.writer), b.layer).register_forward_pre_hook(self.replace(b))
            for b in self.units
        ]
        with hooks(handles):
            yield


def set_ablation(
    flat: Int[Tensor, " k"], blocks: list[Block], replacement: Float[Tensor, " unit"], at: AblateAt = "all"
) -> SetAblation:
    """A `SetAblation` of pool units given by flat index (`pool`), each set to its entry of `replacement`."""
    starts = dict(zip(blocks, offsets(blocks)))
    chosen = split_by_block(flat, blocks)
    values = {block: replacement[idx + starts[block]] for block, idx in chosen.items()}
    return SetAblation(chosen, values, at)
