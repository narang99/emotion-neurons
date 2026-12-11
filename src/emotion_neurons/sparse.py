"""The writer units that make up r, ranked by a greedy search.

- Site: the residual stream entering layer L, at one post-instruction position (the choice of `direction.select`).
- Pool: every unit that writes into it directly, in layers 0 to L - 1, flattened into one index:
  - MLP neurons: the input of `down_proj`; neuron n writes along column n of W_down;
  - attention writers: the input of `o_proj`, one dimension of one head's output; it writes along its column of W_O.
- A unit's part of r is `u_n = Δā_n w_n`.
  - Δā_n: its mean activation at the site, harmful minus harmless, over the train prompts.
  - w_n: its column of W_down or W_O.
  - Only its direct write at the site counts, not paths through later attention or MLPs.
- Greedy: add the unit whose part rebuilds the most of what is still missing of r.
  - Missing part `m = r - sum u_n`. Adding j changes `|m|^2` by `-(2 m.u_j - |u_j|^2)`, its gain.
  - Rebuilt share: `1 - |m|^2 / |r|^2`.
- Control: the same pool in a random order.
"""

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple, Self

import torch
from jaxtyping import Float, Int
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import PreTrainedModel

from .batching import padded
from .data import Split
from .model import Model, decoder_layers, load, prompt_rows, resid_pre

Kind = Literal["mlp", "attn"]
KINDS: list[Kind] = ["mlp", "attn"]
Units = Int[Tensor, " unit"]
Columns = Float[Tensor, "d_model unit"]
PART_CHUNK = 16_384


class Block(NamedTuple):
    """The units of one writer in one layer."""

    kind: Kind
    layer: int
    width: int


def projection(model: PreTrainedModel, kind: Kind, layer: int) -> nn.Linear:
    block = decoder_layers(model)[layer]
    return block.mlp.down_proj if kind == "mlp" else block.self_attn.o_proj


def pool_blocks(model: PreTrainedModel, site_layer: int) -> list[Block]:
    blocks = []
    for layer in range(site_layer):
        blocks += [Block(kind, layer, projection(model, kind, layer).in_features) for kind in KINDS]
    return blocks


def offsets(blocks: list[Block]) -> list[int]:
    starts = [0]
    for block in blocks:
        starts.append(starts[-1] + block.width)
    return starts


def unit_name(unit: int, blocks: list[Block]) -> str:
    starts = offsets(blocks)
    b = next(i for i, stop in enumerate(starts[1:]) if unit < stop)
    return f"{blocks[b].kind} L{blocks[b].layer} #{unit - starts[b]}"


@torch.no_grad()
def columns(model: PreTrainedModel, blocks: list[Block], units: Units) -> Columns:
    """The write direction of each unit, fp32 on the CPU."""
    starts = offsets(blocks)
    out = []
    for unit in units.tolist():
        b = next(i for i, stop in enumerate(starts[1:]) if unit < stop)
        out.append(projection(model, blocks[b].kind, blocks[b].layer).weight[:, unit - starts[b]].float().cpu())
    return torch.stack(out, 1)


@torch.no_grad()
def capture(
    model: PreTrainedModel,
    rows: list[list[int]],
    pad_id: int,
    blocks: list[Block],
    site_layer: int,
    position: int,
    batch_size: int,
) -> tuple[Float[Tensor, "prompt d_model"], Float[Tensor, "prompt unit"]]:
    """Each prompt's residual stream at the site (fp64) and the activation of every pool unit there (fp32)."""
    seen: dict[Block, Tensor] = {}
    handles = [
        projection(model, b.kind, b.layer).register_forward_pre_hook(lambda m, a, b=b: seen.__setitem__(b, a[0])) for b in blocks
    ]
    resid, acts = [], []
    try:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            x = resid_pre(model, site_layer, padded(chunk, pad_id).to(model.device))
            for j, row in enumerate(chunk):
                p = len(row) + position
                resid.append(x[j, p].double().cpu())
                acts.append(torch.cat([seen[b][j, p] for b in blocks]).float().cpu())
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(resid), torch.stack(acts)


def greedy(parts: Float[Tensor, "d_model unit"], target: Float[Tensor, " d_model"], steps: int) -> tuple[Units, Tensor]:
    """The order units are added in, and the share of the target rebuilt after each step."""
    norms2 = (parts * parts).sum(0)
    missing = target.clone()
    chosen = torch.zeros(parts.shape[1], dtype=torch.bool, device=parts.device)
    order, rebuilt = [], []
    for _ in range(steps):
        gain = (2 * (parts.T @ missing) - norms2).masked_fill(chosen, -float("inf"))
        j = int(gain.argmax())
        if gain[j] <= 0:
            break
        missing -= parts[:, j]
        chosen[j] = True
        order.append(j)
        rebuilt.append(1 - float(missing @ missing) / float(target @ target))
    return torch.tensor(order, dtype=torch.long), torch.tensor(rebuilt, dtype=torch.float64)


def unit_parts(W: Columns, shift: Float[Tensor, " unit"], device: str) -> Float[Tensor, "d_model unit"]:
    """`Δā_n w_n` for every unit, multiplied in fp64 and kept in fp32 on `device`, a chunk of units at a time."""
    parts = torch.empty(W.shape, dtype=torch.float32, device=device)
    for start in range(0, W.shape[1], PART_CHUNK):
        cut = slice(start, start + PART_CHUNK)
        parts[:, cut] = (W[:, cut].double() * shift[cut]).float().to(device)
    return parts


@dataclass(frozen=True)
class Ranking:
    """What later steps need: the site's direction, both orders, each unit's shift, and the pool layout."""

    direction: Float[Tensor, " d_model"]
    greedy: Units
    rebuilt: Float[Tensor, " step"]
    random: Units
    shift: Float[Tensor, " unit"]
    blocks: list[Block]

    def save(self, path: Path) -> None:
        layout = torch.tensor([[KINDS.index(b.kind), b.layer, b.width] for b in self.blocks])
        tensors = {
            "direction": self.direction.float(),
            "greedy": self.greedy,
            "rebuilt": self.rebuilt,
            "random": self.random,
            "shift": self.shift.float(),
            "blocks": layout,
        }
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))

    @classmethod
    def load(cls, path: Path) -> Self:
        t = load_file(str(path))
        blocks = [Block(KINDS[k], layer, width) for k, layer, width in t.pop("blocks").tolist()]
        return cls(**t, blocks=blocks)

    def units(self, order: Literal["greedy", "random"], k: int) -> Units:
        units = self.greedy if order == "greedy" else self.random
        assert len(units) >= k, f"the {order} order has {len(units)} units, {k} wanted"
        return units[:k]


@torch.no_grad()
def rank(
    model_cfg: Model, device: str, train: Split, site_layer: int, position: int, steps: int, seed: int, keep: int, batch_size: int
) -> Ranking:
    """Greedy and random orders of the pool. The random order keeps its first `keep` units."""
    model, tokenizer = load(model_cfg, device)
    blocks = pool_blocks(model, site_layer)
    pad_id = tokenizer.pad_token_id
    harmful = capture(model, prompt_rows(tokenizer, train.harmful), pad_id, blocks, site_layer, position, batch_size)
    harmless = capture(model, prompt_rows(tokenizer, train.harmless), pad_id, blocks, site_layer, position, batch_size)
    W = torch.cat([projection(model, b.kind, b.layer).weight.float().cpu() for b in blocks], 1)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    direction = harmful[0].mean(0) - harmless[0].mean(0)
    shift = harmful[1].double().mean(0) - harmless[1].double().mean(0)
    parts = unit_parts(W, shift, device)
    del W
    order, rebuilt = greedy(parts, direction.float().to(device), steps)
    random = torch.randperm(len(shift), generator=torch.Generator().manual_seed(seed))[:keep]
    return Ranking(direction=direction, greedy=order.cpu(), rebuilt=rebuilt, random=random, shift=shift, blocks=blocks)
