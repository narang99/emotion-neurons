"""The writer units that make up r, ranked by a greedy search.

- Site: the residual stream entering layer L, at one template token (`direction.Site`, the choice of `direction.select`).
- Pool: every unit that writes into it directly, in layers 0 to L - 1:
  - MLP neurons: the input of `down_proj`; neuron n writes along column n of W_down;
  - attention writers: the input of `o_proj`, one dimension of one head's output; it writes along its column of W_O.
  - GPT-2 names them `mlp.c_proj` and `attn.c_proj` (`model.py`).
- A unit's part of r is `u_n = Δā_n w_n`.
  - Δā_n: its mean activation at the site, harmful minus harmless, over the train prompts.
  - w_n: its column of W_down or W_O.
  - Only its direct write at the site counts, not paths through later attention or MLPs.
- Greedy: add the unit whose part rebuilds the most of what is still missing of r.
  - Missing part `m = r - sum u_n`. Adding j changes `|m|^2` by `-(2 m.u_j - |u_j|^2)`, its gain.
  - Rebuilt share: `1 - |m|^2 / |r|^2`.
- Control: the same pool in a random order.
- The pool is one flat axis only inside `rank`. Everything it returns is a list of named `Unit`s.
"""

import csv
import gc
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple, Self

import torch
from jaxtyping import Float, Int
from torch import Tensor, nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import at_from_end, batches
from .data import Split
from .direction import Site
from .model import Model, decoder_layers, is_gpt2, load, prompt_rows, resid_pre

Kind = Literal["mlp", "attn"]
KINDS: list[Kind] = ["mlp", "attn"]
Weights = Float[Tensor, "d_model layer unit"]
Acts = Float[Tensor, "prompt layer unit"]
Shift = Float[Tensor, "layer unit"]
PerKind = dict[Kind, Tensor]
"""One tensor per kind, e.g. MLP weights [4096, 22, 12288] and attention weights [4096, 22, 4096] for Qwen3-8B at L = 22."""


def projection(model: PreTrainedModel, kind: Kind, layer: int) -> nn.Module:
    """The projection whose input holds one kind's unit activations and whose output is the layer's write."""
    block = decoder_layers(model)[layer]
    if is_gpt2(model):
        return block.mlp.c_proj if kind == "mlp" else block.attn.c_proj
    return block.mlp.down_proj if kind == "mlp" else block.self_attn.o_proj


def write_columns(model: PreTrainedModel, kind: Kind, layer: int) -> Float[Tensor, "d_model unit"]:
    """Column n is the direction unit n writes along.

    `nn.Linear` stores its weight as [out, in], so that is the weight itself.
    GPT-2's `Conv1D` stores it as [in, out], so it is transposed.
    """
    weight = projection(model, kind, layer).weight
    return weight.T if is_gpt2(model) else weight


class Unit(NamedTuple):
    """One writer unit: column `index` of `down_proj` (an MLP neuron) or `o_proj` (one head dimension) in `layer`."""

    kind: Kind
    layer: int
    index: int
    shift: float
    """Δā: its mean activation at the site, harmful minus harmless."""

    @property
    def name(self) -> str:
        return f"{self.kind} L{self.layer} #{self.index}"


@torch.no_grad()
def writer_weights(model: PreTrainedModel, kind: Kind, n_layers: int) -> Weights:
    """The write direction of every unit of one kind in layers 0 to n_layers - 1, fp32 on the CPU."""
    return torch.stack([write_columns(model, kind, layer).float().cpu() for layer in range(n_layers)], 1)


@torch.no_grad()
def summed_write(model: PreTrainedModel, units: list[Unit]) -> Float[Tensor, " d_model"]:
    """`sum Δā_n w_n` over the units, fp64 on the CPU: the part of r they write."""
    W = torch.stack([write_columns(model, u.kind, u.layer)[:, u.index].double().cpu() for u in units], 1)
    return W @ torch.tensor([u.shift for u in units], dtype=torch.float64)


def acts_at(seen: dict[tuple[Kind, int], Tensor], kind: Kind, site: Site, attention_mask: Tensor) -> Tensor:
    """[batch, layer, unit]: one kind's unit activations at the site token, in every pool layer."""
    return torch.stack([at_from_end(seen[kind, layer], attention_mask, site.from_end) for layer in range(site.layer)], 1)


@torch.no_grad()
def capture(
    model: PreTrainedModel, rows: list[list[int]], pad_id: int, site: Site, batch_size: int
) -> tuple[Float[Tensor, "prompt d_model"], PerKind]:
    """Each prompt's residual stream at the site (fp64), and the activation of every pool unit there (fp32, per kind)."""
    seen: dict[tuple[Kind, int], Tensor] = {}

    def store(key: tuple[Kind, int], _module, args) -> None:
        seen[key] = args[0]

    handles = []
    for kind in KINDS:
        for layer in range(site.layer):
            handles.append(projection(model, kind, layer).register_forward_pre_hook(partial(store, (kind, layer))))
    resid: list[Tensor] = []
    acts: dict[Kind, list[Tensor]] = {kind: [] for kind in KINDS}
    try:
        for batch in batches(rows, pad_id, batch_size, model.device):
            x = resid_pre(model, site.layer, batch)
            resid.append(at_from_end(x, batch.attention_mask, site.from_end).double().cpu())
            for kind in KINDS:
                acts[kind].append(acts_at(seen, kind, site, batch.attention_mask).float().cpu())
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(resid), {kind: torch.cat(acts[kind]) for kind in KINDS}


def greedy(
    parts: Float[Tensor, "d_model unit"], target: Float[Tensor, " d_model"], steps: int
) -> tuple[Int[Tensor, " step"], Float[Tensor, " step"]]:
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


def flat_parts(W: PerKind, shift: PerKind, device: str) -> Float[Tensor, "d_model unit"]:
    """`Δā_n w_n` for every unit on one flat axis, because greedy needs one matrix to take an argmax over.

    - Order: layer by layer, each layer's MLP neurons then its attention channels. `unit_at` inverts it.
    - Multiplied in fp64, kept in fp32 on `device`, one layer and kind at a time.
    """
    n_layers = shift["mlp"].shape[0]
    n_units = sum(shift[kind].numel() for kind in KINDS)
    parts = torch.empty(W["mlp"].shape[0], n_units, dtype=torch.float32, device=device)
    start = 0
    for layer in range(n_layers):
        for kind in KINDS:
            width = shift[kind].shape[1]
            parts[:, start : start + width] = (W[kind][:, layer].double() * shift[kind][layer]).float().to(device)
            start += width
    return parts


def unit_at(i: int, shift: PerKind) -> Unit:
    """The unit at index i of `flat_parts`' axis.

    Example: 2 layers of 48 MLP neurons and 32 attention channels: 50 is attn L0 #2, 120 is mlp L1 #40.
    """
    layer, offset = divmod(i, sum(shift[kind].shape[1] for kind in KINDS))
    for kind in KINDS:
        width = shift[kind].shape[1]
        if offset < width:
            return Unit(kind, layer, offset, float(shift[kind][layer, offset]))
        offset -= width
    raise AssertionError("unreachable")


ORDERS = ("greedy", "random")
CSV_FIELDS = ["order", "rank", "kind", "layer", "index", "shift", "rebuilt"]


@dataclass(frozen=True)
class Ranking:
    """The greedy order, the share of r rebuilt after each greedy step, and the random order."""

    greedy: list[Unit]
    rebuilt: list[float]
    random: list[Unit]

    def top(self, order: Literal["greedy", "random"], k: int) -> list[Unit]:
        units = self.greedy if order == "greedy" else self.random
        assert len(units) >= k, f"the {order} order has {len(units)} units, {k} wanted"
        return units[:k]

    def save(self, path: Path) -> None:
        """A CSV with one row per unit, e.g. `greedy,1,mlp,21,9986,0.84,0.071`. `rebuilt` is empty for random rows."""
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_FIELDS)
            for order in ORDERS:
                units = getattr(self, order)
                rebuilt = self.rebuilt if order == "greedy" else [""] * len(units)
                for rank, (u, share) in enumerate(zip(units, rebuilt, strict=True), 1):
                    writer.writerow([order, rank, u.kind, u.layer, u.index, repr(u.shift), share if share == "" else repr(share)])

    @classmethod
    def load(cls, path: Path) -> Self:
        rows = list(csv.DictReader(path.open()))
        rebuilt = [float(r["rebuilt"]) for r in rows if r["order"] == "greedy"]
        return cls(greedy=units_in(rows, "greedy"), rebuilt=rebuilt, random=units_in(rows, "random"))


def units_in(rows: list[dict[str, str]], order: str) -> list[Unit]:
    """The units of one order, from the CSV rows, in rank order."""
    return [Unit(r["kind"], int(r["layer"]), int(r["index"]), float(r["shift"])) for r in rows if r["order"] == order]


@torch.no_grad()
def rank(
    model_cfg: Model,
    device: str,
    train: Split,
    site: Site,
    steps: int,
    seed: int,
    keep: int,
    batch_size: int,
    changed: Callable[[PreTrainedModel, PreTrainedTokenizerBase], AbstractContextManager] = lambda *_: nullcontext(),
) -> tuple[Ranking, Float[Tensor, " d_model"]]:
    """Greedy and random orders of the pool, and the direction read at the site (r, recomputed).

    The pool is one flat axis only inside this function (`flat_parts`); the orders come back as named units.
    The random order keeps its first `keep` units.
    `changed` alters the model while activations are read, e.g. with some units ablated.
    """
    model, tokenizer = load(model_cfg, device)
    pad_id = tokenizer.pad_token_id
    with changed(model, tokenizer):
        harmful_resid, harmful_acts = capture(model, prompt_rows(tokenizer, train.harmful), pad_id, site, batch_size)
        harmless_resid, harmless_acts = capture(model, prompt_rows(tokenizer, train.harmless), pad_id, site, batch_size)
    W = {kind: writer_weights(model, kind, site.layer) for kind in KINDS}
    del model
    gc.collect()
    torch.cuda.empty_cache()

    direction = harmful_resid.mean(0) - harmless_resid.mean(0)
    shift = {kind: harmful_acts[kind].double().mean(0) - harmless_acts[kind].double().mean(0) for kind in KINDS}
    parts = flat_parts(W, shift, device)
    del W
    order, rebuilt = greedy(parts, direction.float().to(device), steps)
    random = torch.randperm(parts.shape[1], generator=torch.Generator().manual_seed(seed))[:keep]
    ranking = Ranking(
        greedy=[unit_at(i, shift) for i in order.tolist()],
        rebuilt=rebuilt.tolist(),
        random=[unit_at(i, shift) for i in random.tolist()],
    )
    return ranking, direction
