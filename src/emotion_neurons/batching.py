"""Padded batches of token ids.

- Right padding for reads: a row's positions count from the start.
- Left padding for generation: every row ends at the last column.
"""

from collections.abc import Iterator
from typing import Literal, NamedTuple

import torch
from jaxtyping import Float, Int
from torch import Tensor

Side = Literal["left", "right"]


class Batch(NamedTuple):
    input_ids: Int[Tensor, "batch seq"]
    attention_mask: Int[Tensor, "batch seq"]

    def to(self, device: str | torch.device) -> "Batch":
        return Batch(self.input_ids.to(device), self.attention_mask.to(device))


def padded(rows: list[list[int]], pad_id: int, side: Side = "right") -> Batch:
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for j, r in enumerate(rows):
        real = slice(width - len(r), width) if side == "left" else slice(0, len(r))
        ids[j, real] = torch.tensor(r)
        mask[j, real] = 1
    return Batch(ids, mask)


def batches(
    rows: list[list[int]], pad_id: int, batch_size: int, device: str | torch.device, side: Side = "right"
) -> Iterator[Batch]:
    """Rows in input order, `batch_size` at a time, padded and on `device`."""
    for start in range(0, len(rows), batch_size):
        yield padded(rows[start : start + batch_size], pad_id, side).to(device)


def last_positions(attention_mask: Int[Tensor, "batch seq"]) -> Int[Tensor, " batch"]:
    """The last real position of each row, for left or right padding."""
    columns = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return (attention_mask * columns).amax(1)


def at_from_end(x: Float[Tensor, "batch seq *rest"], attention_mask: Int[Tensor, "batch seq"], from_end: int) -> Tensor:
    """Each row's token `from_end` steps back from its last real token, for left or right padding. -1 is the last one.

    Example: a row of 7 real tokens, right padded to 10, with from_end=-3, gives column 4.
    Returns [batch, *rest].
    """
    assert from_end < 0, "count from the end: -1 is the last real token"
    columns = last_positions(attention_mask) + 1 + from_end
    return x[torch.arange(len(x), device=x.device), columns.to(x.device)]
