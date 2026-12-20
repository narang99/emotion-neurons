"""Two groups of chat-template tokens, split by one neuron's activation there.

- Chat tokens: the tokens the template puts after the instruction. The model decides to refuse on them.
- Extreme group: harmful prompts, at the chat tokens where the neuron is below its WikiText p0.1.
- Middle group: harmless prompts, at the chat tokens where it is between its WikiText p45 and p55.
- Both groups hold the same number of examples of each chat token, drawn at random.
  - Otherwise the difference of the means would also hold "which token is this".
  - Example: 120 extreme and 30 middle examples of `assistant` give 30 and 30.
  - A prompt can give several examples, one per chat token.
- Sinks: a chat token whose residual stream is far longer than the other chat tokens' is left out.
"""

from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor
from transformers import PreTrainedModel

from .batching import at_from_end, batches
from .neuron_input import GroupMeans, Hooked, NeuronSite, Sums

EXTREME_BAND, MIDDLE_BAND = (0.0, 0.001), (0.45, 0.55)
SINK_RATIO = 3.0
"""A chat token is a sink if its median length is above this many times the median over the chat tokens."""

Picked = Bool[Tensor, "prompt chat"]


def last_tokens(x: Float[Tensor, "batch seq *rest"], attention_mask: Tensor, n: int) -> Float[Tensor, "batch chat *rest"]:
    """Each row's last n real tokens, in reading order."""
    return torch.stack([at_from_end(x, attention_mask, -k) for k in range(n, 0, -1)], 1)


@dataclass(frozen=True)
class ChatRead:
    """One prompt set at its chat tokens."""

    neuron: Float[Tensor, "prompt chat"]
    length: Float[Tensor, "prompt chat"]
    """The length of resid_mid."""


def chat_batches(model: PreTrainedModel, rows: list[list[int]], pad_id: int, site: NeuronSite, n: int, batch_size: int):
    """(resid_mid [batch, chat, d_model], activations {kind: [batch, chat, layer, unit]}) for each batch of rows."""
    with Hooked(model, site) as hooked:
        for batch in batches(rows, pad_id, batch_size, model.device):
            yield hooked.run(batch, pick=lambda x, mask=batch.attention_mask: last_tokens(x, mask, n))


@torch.no_grad()
def read_chat(model: PreTrainedModel, rows: list[list[int]], pad_id: int, site: NeuronSite, n: int, batch_size: int) -> ChatRead:
    neuron, length = [], []
    for resid_mid, acts in chat_batches(model, rows, pad_id, site, n, batch_size):
        neuron.append(acts["mlp"][:, :, site.layer, site.index].float().cpu())
        length.append(resid_mid.float().norm(dim=-1).cpu())
    return ChatRead(torch.cat(neuron), torch.cat(length))


def sinks(length: Float[Tensor, "prompt chat"]) -> Bool[Tensor, " chat"]:
    per_token = length.median(0).values
    return per_token > SINK_RATIO * per_token.median()


def inside(values: Tensor, edges: tuple[float, float]) -> Tensor:
    return (values >= edges[0]) & (values < edges[1])


def matched(extreme: Picked, middle: Picked, seed: int) -> tuple[Picked, Picked]:
    """Random subsets of both with equal counts of every chat token: the smaller of the two counts."""
    generator = torch.Generator().manual_seed(seed)

    def draw(column: Bool[Tensor, " prompt"], n: int) -> Int[Tensor, " n"]:
        at = column.nonzero().squeeze(1)
        return at[torch.randperm(len(at), generator=generator)[:n]]

    kept = torch.zeros_like(extreme), torch.zeros_like(middle)
    for token in range(extreme.shape[1]):
        n = int(min(extreme[:, token].sum(), middle[:, token].sum()))
        for group, out in zip((extreme, middle), kept, strict=True):
            out[draw(group[:, token], n), token] = True
    return kept


@torch.no_grad()
def picked_means(
    model: PreTrainedModel, name: str, rows: list[list[int]], keep: Picked, pad_id: int, site: NeuronSite, batch_size: int
) -> tuple[GroupMeans, Float[Tensor, "example d_model"]]:
    """The group's means, and resid_mid of each example in the order of `keep.nonzero()`."""
    sums, examples, start = Sums(name), [], 0
    for resid_mid, acts in chat_batches(model, rows, pad_id, site, keep.shape[1], batch_size):
        now = keep[start : start + len(resid_mid)].to(resid_mid.device)
        sums.add(resid_mid, acts, now)
        examples.append(resid_mid[now].float().cpu())
        start += len(resid_mid)
    return sums.means(site), torch.cat(examples)
