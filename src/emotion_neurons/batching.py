"""Batches of token ids for the model, in one place: chunking, padding, device moves and row order.

- A call site only says what to do with one batch.
- Rows are batched in input order unless the caller passes an `order`.
  - Sorting changes which rows share a batch and how much padding they get, so it is never the default.
- Each `Batch` carries `index`, where its rows sit in the input.
  - `map_rows` uses it to give results back in input order.
- Read masks and hook state stay with the caller, since they differ between experiments.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Literal, NamedTuple

import torch
from jaxtyping import Bool, Int
from torch import Tensor

Side = Literal["left", "right"]
"""Right padding for reads; left padding for generation, so every row ends at the last column."""


class Batch(NamedTuple):
    input_ids: Int[Tensor, "batch seq"]
    attention_mask: Int[Tensor, "batch seq"]
    index: list[int]
    """Where each row sits in the input."""


def chunks[T](items: Sequence[T], size: int) -> Iterator[list[T]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def padded(rows: list[list[int]], pad_id: int, side: Side = "right") -> tuple[Int[Tensor, "batch seq"], Int[Tensor, "batch seq"]]:
    """(input_ids, attention_mask), padded to the longest row."""
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for j, r in enumerate(rows):
        real = slice(width - len(r), width) if side == "left" else slice(0, len(r))
        ids[j, real] = torch.tensor(r)
        mask[j, real] = 1
    return ids, mask


def position_mask(positions: list[list[int]], width: int) -> Bool[Tensor, "batch seq"]:
    """True at the given positions of each row. Positions count from the start, so rows must be right padded."""
    mask = torch.zeros((len(positions), width), dtype=torch.bool)
    for j, p in enumerate(positions):
        mask[j, p] = True
    return mask


def last_positions(attention_mask: Int[Tensor, "batch seq"]) -> Int[Tensor, " batch"]:
    """The last real position of each row, for left or right padding.

    The column index where the mask is 1, maxed over the row: n - 1 for right padding, width - 1 for left.
    """
    columns = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return (attention_mask * columns).amax(1)


def longest_first(rows: list[list[int]]) -> list[int]:
    """An order that puts rows of similar length in one batch, to waste little padding."""
    return sorted(range(len(rows)), key=lambda i: -len(rows[i]))


def batches(
    rows: list[list[int]],
    pad_id: int,
    batch_size: int,
    device: str | torch.device,
    *,
    side: Side = "right",
    order: list[int] | None = None,
) -> Iterator[Batch]:
    """Padded batches on `device`, taking rows in `order` (input order by default)."""
    order = list(range(len(rows))) if order is None else order
    for index in chunks(order, batch_size):
        ids, mask = padded([rows[i] for i in index], pad_id, side)
        yield Batch(ids.to(device), mask.to(device), index)


def map_rows[T](batched: Iterable[Batch], run: Callable[[Batch], Sequence[T]]) -> list[T]:
    """`run` gives one result per row of a batch. The results come back in input order."""
    results: dict[int, T] = {}
    for batch in batched:
        results.update(zip(batch.index, run(batch), strict=True))
    return [results[i] for i in range(len(results))]
