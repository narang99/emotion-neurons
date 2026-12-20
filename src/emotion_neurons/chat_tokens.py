"""Two groups of chat tokens, split by what one neuron does there.

- Chat tokens: the tokens the template puts after the instruction, such as `<|im_end|>` and `assistant`.
- Extreme group: harmful prompts, at the chat tokens where the neuron is below its WikiText p0.1.
- Middle group: harmless prompts, at the chat tokens where it is between its WikiText p45 and p55.
- Both groups hold the same number of examples of each chat token, drawn at random.
  - Otherwise the difference of their means would also hold "which token is this".
  - Example: 120 extreme and 30 middle examples of `assistant` give 30 and 30.
- Only for neurons that harmful prompts push down. A neuron they push up has no extreme examples here.
"""

from functools import partial

import torch
from jaxtyping import Bool, Float, Int
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel

from .batching import at_from_end, batches
from .neuron_input import GroupMeans, Hooked, NeuronSite, Sums

EXTREME_BELOW = 0.001
MIDDLE_BAND = (0.45, 0.55)
"""Quantiles of the neuron's activation on WikiText."""

Picked = Bool[Tensor, "prompt chat"]
"""Which chat tokens of which prompts are in a group."""


class TokenCount(BaseModel):
    """How many examples one chat token gives. `kept` is the smaller of the two counts."""

    token: str
    from_end: int
    extreme: int
    middle: int
    kept: int
    harmful_mean: float
    """The neuron's mean activation at this token, over all harmful prompts."""
    harmless_mean: float


def last_tokens(x: Float[Tensor, "batch seq *rest"], attention_mask: Tensor, n: int) -> Float[Tensor, "batch chat *rest"]:
    """Each row's last n real tokens, in reading order."""
    return torch.stack([at_from_end(x, attention_mask, -k) for k in range(n, 0, -1)], 1)


def neuron_at_chat_tokens(
    model: PreTrainedModel, rows: list[list[int]], n_chat: int, pad_id: int, site: NeuronSite, batch_size: int
) -> Float[Tensor, "prompt chat"]:
    values = []
    with Hooked(model, site) as hooked:
        for batch in batches(rows, pad_id, batch_size, model.device):
            _, acts = hooked.run(batch, partial(last_tokens, attention_mask=batch.attention_mask, n=n_chat))
            values.append(acts["mlp"][:, :, site.layer, site.index].float().cpu())
    return torch.cat(values)


def split(
    harmful: Float[Tensor, "harmful chat"], harmless: Float[Tensor, "harmless chat"], text: Float[Tensor, " token"]
) -> tuple[Picked, Picked]:
    """The extreme and the middle examples, from the neuron's activations on the prompts and on WikiText."""
    extreme_edge, low, high = (float(torch.quantile(text.double(), q)) for q in (EXTREME_BELOW, *MIDDLE_BAND))
    return harmful < extreme_edge, (harmless >= low) & (harmless < high)


def match_counts(extreme: Picked, middle: Picked, seed: int) -> tuple[Picked, Picked]:
    """Random subsets of both groups, with equal counts of every chat token."""
    generator = torch.Generator().manual_seed(seed)

    def draw(column: Bool[Tensor, " prompt"], n: int) -> Int[Tensor, " n"]:
        prompts = column.nonzero().squeeze(1)
        return prompts[torch.randperm(len(prompts), generator=generator)[:n]]

    kept_extreme, kept_middle = torch.zeros_like(extreme), torch.zeros_like(middle)
    for token in range(extreme.shape[1]):
        n = int(min(extreme[:, token].sum(), middle[:, token].sum()))
        kept_extreme[draw(extreme[:, token], n), token] = True
        kept_middle[draw(middle[:, token], n), token] = True
    return kept_extreme, kept_middle


def chat_token_means(
    model: PreTrainedModel, name: str, rows: list[list[int]], keep: Picked, pad_id: int, site: NeuronSite, batch_size: int
) -> GroupMeans:
    """The means over the kept chat tokens of one prompt set."""
    sums = Sums(name)
    with Hooked(model, site) as hooked:
        batch_keeps = keep.split(batch_size)
        for batch, batch_keep in zip(batches(rows, pad_id, batch_size, model.device), batch_keeps, strict=True):
            pick = partial(last_tokens, attention_mask=batch.attention_mask, n=keep.shape[1])
            resid_mid, acts = hooked.run(batch, pick)
            sums.add(resid_mid, acts, batch_keep.to(resid_mid.device))
    return sums.means(site)


def token_counts(
    tokens: list[str],
    harmful: Float[Tensor, "harmful chat"],
    harmless: Float[Tensor, "harmless chat"],
    extreme: Picked,
    middle: Picked,
) -> list[TokenCount]:
    counts = []
    for i, token in enumerate(tokens):
        n_extreme, n_middle = int(extreme[:, i].sum()), int(middle[:, i].sum())
        counts.append(
            TokenCount(
                token=token,
                from_end=i - len(tokens),
                extreme=n_extreme,
                middle=n_middle,
                kept=min(n_extreme, n_middle),
                harmful_mean=float(harmful[:, i].mean()),
                harmless_mean=float(harmless[:, i].mean()),
            )
        )
    return counts
