"""Where the units of each sparse set sit in their own activation distribution, when the model reads a harmful prompt.

- A unit's distribution: its activations on the intact model over WikiText-2 chunks, the text its median comes from.
- A unit's harmful (harmless) percentile: the share of those tokens below its mean activation at r's site over the
  harmful (harmless) train prompts. Example: 99.95 is a mean above all but 1 in 2000 tokens.
- Units of Hydra set i are also read with the sets before it ablated, as they were when the set was found.
  The percentile is still of the intact model's distribution, so the two are comparable.
"""

import csv
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import NamedTuple

from jaxtyping import Float
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .data import CATEGORIES, Split
from .direction import Site
from .medians import UnitKey, key
from .model import prompt_rows
from .sparse import PerKind, Unit, capture

Means = dict[str, PerKind]
"""Per prompt category, every unit's mean activation at the site, as {kind: [layer, unit]}."""


class Row(NamedTuple):
    """One unit of one set. The `found_` values are with the sets before it ablated; for set 0 and random they are the same."""

    set: str
    rank: int
    kind: str
    layer: int
    index: int
    shift: float
    harmful: float
    harmless: float
    found_harmful: float
    found_harmless: float


def prompt_means(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: Split,
    site: Site,
    batch_size: int,
    changed: Callable[[], AbstractContextManager] = nullcontext,
) -> Means:
    means = {}
    with changed():
        for category in CATEGORIES:
            rows = prompt_rows(tokenizer, getattr(prompts, category))
            _, acts = capture(model, rows, tokenizer.pad_token_id, site, batch_size)
            means[category] = {kind: a.double().mean(0) for kind, a in acts.items()}
    return means


def percentile(text: Float[Tensor, " token"], value: float) -> float:
    """The share of text tokens below the value, in percent."""
    return 100 * float((text < value).double().mean())


def rows_of(name: str, units: list[Unit], text: dict[UnitKey, Tensor], intact: Means, found: Means) -> list[Row]:
    def at(means: Means, category: str, u: Unit) -> float:
        return percentile(text[key(u)], float(means[category][u.kind][u.layer, u.index]))

    return [
        Row(name, rank, *key(u), u.shift, *(at(means, c, u) for means in (intact, found) for c in CATEGORIES))
        for rank, u in enumerate(units, 1)
    ]


def save_rows(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(Row._fields)
        writer.writerows(rows)


def depth(percent: float, shift: float) -> float:
    """The percentile on the side harmful prompts push the unit to: 99.9 is p99.9 if they push it up, p0.1 if down."""
    return percent if shift > 0 else 100 - percent
