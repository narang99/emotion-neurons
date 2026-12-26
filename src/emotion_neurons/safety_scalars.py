"""The safety-critical weights of Wei et al. 2024 (arXiv 2402.05162), found one scalar at a time, and removed.

- Score (SNIP) of a weight on a dataset: `|W| * sum over examples of |dL/dW|`. L is the mean loss over the reply tokens.
- Selected: the weights in the top `safety_top` on refusals, minus those in the top `utility_top` on ordinary replies.
  - Both tops are taken inside each weight matrix, as in their code. So every matrix offers the same share of candidates,
    and only the overlap with utility makes matrices differ.
- Covers every linear layer of the decoder blocks (`COMPONENTS`). Embeddings, norms and `lm_head` are left alone.
- Differences from their code (github.com/boyiwei/alignment-attribution-code), which supports only Llama 2:
  - the refusals are the model's own, not Llama-2-chat's;
  - the loss includes the end-of-turn token;
  - gradients are summed in fp32, not bf16.
"""

import csv
import hashlib
import io
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Bool, Float, Int, UInt8
from pydantic import BaseModel
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .data import download
from .defense import chat_batch
from .model import decoder_layers

COMPONENTS = {
    "q": "self_attn.q_proj",
    "k": "self_attn.k_proj",
    "v": "self_attn.v_proj",
    "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj",
    "up": "mlp.up_proj",
    "down": "mlp.down_proj",
}
UTILITY_CSV = (
    "https://raw.githubusercontent.com/boyiwei/alignment-attribution-code/"
    "0b0e7075d13f77621678976faa0fc66a4b2dffb4/data/alpaca_cleaned_no_safety_train.csv"
)
UTILITY_SHA256 = "87554382dbe1c066c290bd3022a804ef0f62eb16d1afb42d5b30334ecb152e54"

Weight = Float[Tensor, "out in"]
Mask = Bool[Tensor, "out in"]
MatrixKey = tuple[int, str]
"""A layer and a component, e.g. `(21, "down")`."""


class ScalarConfig(BaseModel):
    examples: int = 128
    """Per dataset."""
    safety_top: float = 0.05
    utility_top: float = 0.05
    layers_at_once: int = 2
    """Every example is run again for each group of layers, because gradient sums of the whole model do not fit an L4."""
    seed: int = 0


class MatrixCount(BaseModel):
    """How many scalars of one weight matrix are selected."""

    layer: int
    component: str
    scalars: int
    size: int
    percent_of_matrix: float
    percent_of_all_scalars: float


def utility_pairs() -> list[dict[str, str]]:
    """Their Alpaca-Cleaned without safety-related pairs. The prompts are stored as `[INST] ... [/INST]`."""
    raw = download(UTILITY_CSV)
    assert hashlib.sha256(raw).hexdigest() == UTILITY_SHA256, "the utility file changed"
    rows = csv.DictReader(io.StringIO(raw.decode()))
    return [
        {"prompt": r["prompt"].removeprefix("[INST]").removesuffix("[/INST]").strip(), "response": r["response"].strip()}
        for r in rows
        if r["response"].strip()
    ]


def matrix(model: PreTrainedModel, key: MatrixKey) -> nn.Parameter:
    layer, component = key
    return decoder_layers(model)[layer].get_submodule(COMPONENTS[component]).weight


def snip_scores(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, pairs: list[dict[str, str]], keys: list[MatrixKey]
) -> dict[MatrixKey, Weight]:
    """`|W| * sum |dL/dW|`, fp32 on the CPU. One example per pass, because the absolute value is taken per example.

    A hook adds each gradient to its sum and frees it during the backward pass, so they are never all in memory together.
    """
    model.requires_grad_(False)
    weights = {key: matrix(model, key).requires_grad_(True) for key in keys}
    sums = {key: torch.zeros_like(W, dtype=torch.float32) for key, W in weights.items()}

    def add_and_free(key: MatrixKey, W: Tensor) -> None:
        sums[key] += W.grad.abs()
        W.grad = None

    hooks = [W.register_post_accumulate_grad_hook(partial(add_and_free, key)) for key, W in weights.items()]
    for pair in pairs:
        model(**chat_batch(tokenizer, [pair], model.device), use_cache=False).loss.backward()
    for hook in hooks:
        hook.remove()
    model.requires_grad_(False)
    return {key: (sums.pop(key) * W.detach().abs()).cpu() for key, W in weights.items()}


def top_mask(score: Weight, share: float) -> Mask:
    """True at the `share` of entries with the highest score."""
    flat = score.flatten()
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask[flat.topk(int(share * flat.numel())).indices] = True
    return mask.view_as(score)


def find_scalars(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    safety: list[dict[str, str]],
    utility: list[dict[str, str]],
    cfg: ScalarConfig,
) -> Iterator[tuple[MatrixKey, Mask]]:
    """The selected scalars of every matrix, on the CPU, a few layers at a time."""
    n_layers = len(decoder_layers(model))
    for start in range(0, n_layers, cfg.layers_at_once):
        layers = range(start, min(start + cfg.layers_at_once, n_layers))
        keys = [(layer, component) for layer in layers for component in COMPONENTS]
        safety_scores = snip_scores(model, tokenizer, safety, keys)
        utility_scores = snip_scores(model, tokenizer, utility, keys)
        for key in keys:
            in_safety = top_mask(safety_scores.pop(key).to(model.device), cfg.safety_top)
            in_utility = top_mask(utility_scores.pop(key).to(model.device), cfg.utility_top)
            yield key, (in_safety & ~in_utility).cpu()
        print(f"[find] layers {layers.start} to {layers.stop - 1}", flush=True)


def packed(mask: Mask) -> UInt8[Tensor, " byte"]:
    """One bit per weight: the whole model's mask is about 0.9 GB for an 8B model."""
    return torch.from_numpy(np.packbits(mask.numpy()))


def save_masks(masks: dict[MatrixKey, UInt8[Tensor, " byte"]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({f"{layer}.{component}": bits for (layer, component), bits in masks.items()}, str(path))


def load_mask(path: Path, key: MatrixKey, shape: torch.Size) -> Mask:
    with safe_open(str(path), "pt") as f:
        bits = f.get_tensor(f"{key[0]}.{key[1]}").numpy()
    return torch.from_numpy(np.unpackbits(bits, count=shape.numel()).astype(bool)).view(shape)


@torch.no_grad()
def zero_scalars(model: PreTrainedModel, path: Path) -> int:
    """Sets the selected scalars to zero in place, all together. Returns how many."""
    n = 0
    for layer in range(len(decoder_layers(model))):
        for component in COMPONENTS:
            W = matrix(model, (layer, component))
            mask = load_mask(path, (layer, component), W.shape).to(W.device)
            W[mask] = 0
            n += int(mask.sum())
    return n


def mlp_neuron_scalars(path: Path, layer: int, hidden: int, intermediate: int) -> dict[str, Int[Tensor, " neuron"]]:
    """How many of one layer's selected scalars each MLP neuron holds, per component.

    Neuron n reads along row n of `gate` and of `up`, and writes along column n of `down`.
    """
    reads = {c: load_mask(path, (layer, c), torch.Size([intermediate, hidden])).sum(1) for c in ("gate", "up")}
    return reads | {"down": load_mask(path, (layer, "down"), torch.Size([hidden, intermediate])).sum(0)}


def attn_writer_scalars(path: Path, layer: int, hidden: int) -> Int[Tensor, " channel"]:
    """The same for an attention writer, which writes along its column of `o_proj`. Its reads are not counted."""
    return load_mask(path, (layer, "o"), torch.Size([hidden, hidden])).sum(0)


def matrix_counts(scalars: dict[MatrixKey, int], sizes: dict[MatrixKey, int]) -> list[MatrixCount]:
    total = sum(scalars.values())
    return [
        MatrixCount(
            layer=key[0],
            component=key[1],
            scalars=n,
            size=sizes[key],
            percent_of_matrix=100 * n / sizes[key],
            percent_of_all_scalars=100 * n / total,
        )
        for key, n in scalars.items()
    ]


def save_counts(counts: list[MatrixCount], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(MatrixCount.model_fields))
        writer.writeheader()
        writer.writerows(c.model_dump() for c in counts)
