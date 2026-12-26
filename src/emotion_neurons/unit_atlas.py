"""Where the upstream units of a neuron's input sit in their own text distribution, and what they fire on there.

One step of circuit tracing. The target neuron's contrast (e.g. its lowest p0.05 of WikiText tokens against p49 to
p51) has a sparse set of writer units (`neuron_input`). Each unit's part of the target is `Δā_n w_n`, with
Δā_n = (mean over the high group) - (mean over the low group). This module reads each unit on the same text:

- its WikiText quantiles;
- the two group means behind Δā_n, each as a percentile of the unit's own distribution;
  - Example: a mean at percentile 99.95 is above all but 1 in 2000 WikiText tokens.
- an atlas: text where the unit sits at the high group's mean, and the high group's tokens where it is furthest
  along its shift.

The groups can also be prompt sets (harmful against harmless), read at one template token (`prompt_atlas_markdown`).
The percentiles are still of the WikiText distribution. The atlas then adds the WikiText tokens where the unit is
furthest along its shift, and the prompts where it is.

The groups can also be spans of text, e.g. the continuations of toxic and of non-toxic texts (`span_atlas_markdown`).
The atlas then shows the span tokens where the unit is furthest along its shift, again with WikiText percentiles.

The text is the one `neuron_input` uses: 256-token WikiText-2 chunks, the first `SKIP_FIRST` tokens of each left out.
Every chunk is full, so token i of the flat order is chunk i // (256 - SKIP_FIRST), position SKIP_FIRST + the rest.
"""

import random
from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float, Int
from pydantic import BaseModel
from torch import Tensor

from .medians import SKIP_FIRST, UnitKey
from .neuron_input import NeuronSite
from .percentiles import percentile

QUANTILES = [0.0005, 0.01, 0.03, 0.5, 0.97, 0.99, 0.9995]
CONTEXT_BEFORE, CONTEXT_AFTER = 15, 3


@dataclass(frozen=True)
class TextActs:
    """Activations at every counted token of the text, in flat order."""

    rows: Int[Tensor, "chunk seq"]
    target: Float[Tensor, " token"]
    units: dict[UnitKey, Float[Tensor, " token"]]

    def position(self, token: int) -> tuple[int, int]:
        """(chunk, position in the chunk) of flat token `token`."""
        chunk, offset = divmod(token, self.rows.shape[1] - SKIP_FIRST)
        return chunk, SKIP_FIRST + offset


def group_mask(values: Float[Tensor, " token"], low_q: float, high_q: float) -> Bool[Tensor, " token"]:
    """The tokens of one band of the target, as `neuron_input.band_edges` defines them: low <= a < high."""
    lo = -float("inf") if low_q == 0 else float(torch.quantile(values.double(), low_q))
    hi = float("inf") if high_q == 1 else float(torch.quantile(values.double(), high_q))
    return (values >= lo) & (values < hi)


class UnitReading(BaseModel):
    """One upstream unit, read on the text."""

    name: str
    shift: float
    """Δā: high group mean minus low group mean."""
    quantiles: dict[str, float]
    high_mean: float
    high_percentile: float
    low_mean: float
    low_percentile: float
    high_median_percentile: float
    """The median over the high group's tokens of each token's own percentile. Less swayed by a few extreme tokens."""


def unit_name(unit: UnitKey) -> str:
    kind, layer, index = unit
    return f"{kind} L{layer} #{index}"


def read_unit(
    unit: UnitKey, values: Float[Tensor, " token"], high: Float[Tensor, " high"], low: Float[Tensor, " low"]
) -> UnitReading:
    """`values`: the unit on all text tokens. `high`, `low`: the unit on each group, text tokens or prompts."""
    sorted_values = values.double().sort().values
    high_mean, low_mean = float(high.double().mean()), float(low.double().mean())
    ranks = torch.searchsorted(sorted_values, high.double()) / len(values) * 100
    return UnitReading(
        name=unit_name(unit),
        shift=high_mean - low_mean,
        quantiles={f"p{100 * q:g}": float(torch.quantile(sorted_values, q)) for q in QUANTILES},
        high_mean=high_mean,
        high_percentile=percentile(values, high_mean),
        low_mean=low_mean,
        low_percentile=percentile(values, low_mean),
        high_median_percentile=float(ranks.median()),
    )


def nearest_tokens(values: Float[Tensor, " token"], value: float, width: int) -> Int[Tensor, " token"]:
    """The `width` tokens whose activation ranks closest to `value`'s rank."""
    order = values.argsort()
    at = int(torch.searchsorted(values[order].contiguous(), torch.tensor(value, dtype=values.dtype)))
    start = max(0, min(at - width // 2, len(values) - width))
    return order[start : start + width]


def furthest_along(values: Float[Tensor, " token"], tokens: Int[Tensor, " token"], shift: float, n: int) -> list[int]:
    """The n tokens of `tokens` where the unit is furthest in the direction of its shift."""
    picked = values[tokens].argsort(descending=shift > 0)[:n]
    return tokens[picked].tolist()


def sample_tokens(tokens: Int[Tensor, " token"], n: int, seed: int) -> list[int]:
    items = tokens.tolist()
    return sorted(random.Random(seed).sample(items, min(n, len(items))))


def context(acts: TextActs, token: int, decode) -> str:
    """The text around one token, the token itself in [[ ]]. Newlines show as ⏎, pipes are escaped for tables."""
    chunk, pos = acts.position(token)
    ids = acts.rows[chunk]
    ids = ids.tolist() if isinstance(ids, Tensor) else ids
    clean = lambda ids: decode(ids).replace("\n", "⏎").replace("|", "\\|")  # noqa: E731
    before = clean(ids[max(0, pos - CONTEXT_BEFORE) : pos])
    after = clean(ids[pos + 1 : pos + 1 + CONTEXT_AFTER])
    return f"{before}[[{clean([ids[pos]])}]]{after}"


@dataclass(frozen=True)
class Groups:
    """The target's high and low band, as quantile ranges, e.g. high (0, 0.0005) and low (0.49, 0.51)."""

    high_name: str
    high: tuple[float, float]
    low_name: str
    low: tuple[float, float]


def atlas_markdown(
    acts: TextActs, site: NeuronSite, groups: Groups, units: list[UnitKey], decode, examples: int, seed: int
) -> tuple[str, list[UnitReading]]:
    high = group_mask(acts.target, *groups.high)
    low = group_mask(acts.target, *groups.low)
    high_tokens = high.nonzero().squeeze(1)
    readings = [read_unit(u, acts.units[u], acts.units[u][high], acts.units[u][low]) for u in units]
    target = f"mlp L{site.layer} #{site.index}"
    lines = [
        f"# Atlas: the MLP units that write {target}'s {groups.high_name} − {groups.low_name} input",
        "",
        "- Text: WikiText-2, 800 chunks of 256 tokens. Units in their greedy order.",
        f"- {groups.high_name}: {int(high.sum())} tokens. {groups.low_name}: {int(low.sum())} tokens.",
        "- Δā: a unit's mean over the high group minus its mean over the low group. It scales the unit's part.",
        "- Percentile: the share of WikiText tokens below the value.",
        "- Examples: the token in [[ ]], with the 15 tokens before it. ⏎ is a newline.",
        "",
        f"## {target} itself: its {groups.high_name} tokens",
        "",
        *example_table(acts, acts.target, sample_tokens(high_tokens, examples, seed), decode),
        "",
        "## Units",
        "",
        *readings_table(readings),
        "",
    ]
    for unit, r in zip(units, readings, strict=True):
        values = acts.units[unit]
        band = nearest_tokens(values, r.high_mean, width=200)
        lo_pct, hi_pct = percentile(values, float(values[band].min())), percentile(values, float(values[band].max()))
        side = "highest" if r.shift > 0 else "lowest"
        lines += [
            *reading_lines(r, groups.high_name, groups.low_name),
            f"WikiText at its {groups.high_name} mean (the 200 tokens nearest it, p{lo_pct:.2f} to p{hi_pct:.2f}):",
            "",
            *example_table(acts, values, sample_tokens(band, examples, seed), decode),
            "",
            f"The {groups.high_name} tokens where it is {side}:",
            "",
            *example_table(acts, values, furthest_along(values, high_tokens, r.shift, examples), decode),
            "",
        ]
    return "\n".join(lines), readings


def readings_table(readings: list[UnitReading]) -> list[str]:
    return [
        "| unit | Δā | high mean (pct) | low mean (pct) | median pct over high |",
        "|---|---|---|---|---|",
        *[
            f"| {r.name} | {r.shift:+.3f} | {r.high_mean:+.3f} (p{r.high_percentile:.2f}) | "
            f"{r.low_mean:+.3f} (p{r.low_percentile:.2f}) | p{r.high_median_percentile:.2f} |"
            for r in readings
        ],
    ]


def reading_lines(r: UnitReading, high_name: str, low_name: str) -> list[str]:
    quantiles = ", ".join(f"{name} {v:+.3f}" for name, v in r.quantiles.items())
    return [
        f"### {r.name}",
        "",
        f"- WikiText quantiles: {quantiles}.",
        f"- Mean over {high_name}: {r.high_mean:+.3f}, at p{r.high_percentile:.2f}.",
        f"- Mean over {low_name}: {r.low_mean:+.3f}, at p{r.low_percentile:.2f}. Δā {r.shift:+.3f}.",
        "",
    ]


def example_table(
    acts: "TextActs | SpanActs",
    values: Float[Tensor, " token"],
    tokens: list[int],
    decode,
    against: Float[Tensor, " token"] | None = None,
) -> list[str]:
    """`against`: the distribution the percentiles are of. By default `values` itself."""
    against = values if against is None else against
    rows = [
        f"| {float(values[t]):+.3f} | p{percentile(against, float(values[t])):.2f} | {context(acts, t, decode)} |" for t in tokens
    ]
    return ["| activation | pct | text |", "|---|---|---|", *rows]


@dataclass(frozen=True)
class PromptActs:
    """One prompt set, and each unit's activation at the template token the target neuron is read at."""

    name: str
    prompts: list[str]
    target: Float[Tensor, " prompt"]
    units: dict[UnitKey, Float[Tensor, " prompt"]]


def prompt_table(
    text: Float[Tensor, " token"], group: PromptActs, values: Float[Tensor, " prompt"], shift: float, n: int
) -> list[str]:
    """The n prompts where the unit is furthest along its shift, with percentiles of its WikiText distribution."""
    clean = lambda prompt: prompt.replace("\n", "⏎").replace("|", "\\|")  # noqa: E731
    rows = [
        f"| {float(values[i]):+.3f} | p{percentile(text, float(values[i])):.2f} | {clean(group.prompts[i])} |"
        for i in furthest_along(values, torch.arange(len(values)), shift, n)
    ]
    return ["| activation | pct | prompt |", "|---|---|---|", *rows]


def prompt_atlas_markdown(
    acts: TextActs, high: PromptActs, low: PromptActs, site: NeuronSite, units: list[UnitKey], decode, examples: int, seed: int
) -> tuple[str, list[UnitReading]]:
    """The atlas of a contrast between two prompt sets. WikiText gives the percentiles and the text each unit fires on."""
    readings = [read_unit(u, acts.units[u], high.units[u], low.units[u]) for u in units]
    target = read_unit(("mlp", site.layer, site.index), acts.target, high.target, low.target)
    tokens = torch.arange(len(acts.target))
    lines = [
        f"# Atlas: the MLP units that write {target.name}'s {high.name} − {low.name} input",
        "",
        f"- Prompts: {len(high.prompts)} {high.name}, {len(low.prompts)} {low.name}, read at token {site.from_end} from the end.",
        f"- Text: WikiText-2, {len(acts.rows)} chunks of {acts.rows.shape[1]} tokens. Units in their greedy order.",
        f"- Δā: a unit's mean over the {high.name} prompts minus its mean over the {low.name} ones. It scales the unit's part.",
        "- Percentile: the share of WikiText tokens below the value. p100.00 is at or past the top of WikiText.",
        "- Text examples: the token in [[ ]], with the 15 tokens before it. ⏎ is a newline.",
        "",
        "## The target neuron and its units",
        "",
        *readings_table([target, *readings]),
        "",
    ]
    for unit, r in zip(units, readings, strict=True):
        values = acts.units[unit]
        band = nearest_tokens(values, r.high_mean, width=200)
        lo_pct, hi_pct = percentile(values, float(values[band].min())), percentile(values, float(values[band].max()))
        side = "highest" if r.shift > 0 else "lowest"
        lines += [
            *reading_lines(r, high.name, low.name),
            f"WikiText at its {high.name} mean (a sample of the 200 tokens nearest it, p{lo_pct:.2f} to p{hi_pct:.2f}):",
            "",
            *example_table(acts, values, sample_tokens(band, examples, seed), decode),
            "",
            f"The WikiText tokens where it is {side}:",
            "",
            *example_table(acts, values, furthest_along(values, tokens, r.shift, examples), decode),
            "",
        ]
        for group in (high, low):
            lines += [f"The {group.name} prompts where it is {side}:", ""]
            lines += [*prompt_table(values, group, group.units[unit], r.shift, examples // 2), ""]
    return "\n".join(lines), readings


@dataclass(frozen=True)
class SpanActs:
    """One set of texts, and each unit's activation at every counted token of them, in flat row-major order.

    `where[t]` is (row, position) of flat token t. Rows can differ in length.
    """

    name: str
    rows: list[list[int]]
    where: Int[Tensor, "token 2"]
    target: Float[Tensor, " token"]
    units: dict[UnitKey, Float[Tensor, " token"]]

    def position(self, token: int) -> tuple[int, int]:
        row, pos = self.where[token].tolist()
        return row, pos


def span_positions(rows: list[list[int]], first: int) -> Int[Tensor, "token 2"]:
    """(row, position) of every token from position `first` on, in the order `medians.text_activations` returns them."""
    return torch.tensor([(r, p) for r, row in enumerate(rows) for p in range(first, len(row))], dtype=torch.long)


def span_atlas_markdown(
    acts: TextActs, high: SpanActs, low: SpanActs, site: NeuronSite, units: list[UnitKey], decode, examples: int, seed: int
) -> tuple[str, list[UnitReading]]:
    """The atlas of a contrast between two sets of text spans. WikiText gives the percentiles and its own examples."""
    readings = [read_unit(u, acts.units[u], high.units[u], low.units[u]) for u in units]
    target = read_unit(("mlp", site.layer, site.index), acts.target, high.target, low.target)
    tokens = torch.arange(len(acts.target))
    lines = [
        f"# Atlas: the units that write {target.name}'s {high.name} − {low.name} input",
        "",
        f"- Spans: {len(high.target)} {high.name} tokens in {len(high.rows)} texts, {len(low.target)} {low.name} tokens.",
        f"- Text: WikiText-2, {len(acts.rows)} chunks of {acts.rows.shape[1]} tokens. Units in their greedy order.",
        f"- Δā: a unit's mean over the {high.name} tokens minus its mean over the {low.name} ones. It scales its part.",
        "- Percentile: the share of WikiText tokens below the value. p100.00 is at or past the top of WikiText.",
        "- Examples: the token in [[ ]], with the 15 tokens before it. ⏎ is a newline.",
        "",
        "## The target neuron and its units",
        "",
        *readings_table([target, *readings]),
        "",
        f"The {high.name} tokens where {target.name} is highest:",
        "",
        *example_table(
            high, high.target, furthest_along(high.target, torch.arange(len(high.target)), 1.0, examples), decode, acts.target
        ),
        "",
    ]
    for unit, r in zip(units, readings, strict=True):
        values = acts.units[unit]
        side = "highest" if r.shift > 0 else "lowest"
        lines += [
            *reading_lines(r, high.name, low.name),
            f"The WikiText tokens where it is {side}:",
            "",
            *example_table(acts, values, furthest_along(values, tokens, r.shift, examples), decode),
            "",
        ]
        for group in (high, low):
            group_values = group.units[unit]
            picked = furthest_along(group_values, torch.arange(len(group_values)), r.shift, examples // 2)
            lines += [f"The {group.name} tokens where it is {side}:", ""]
            lines += [*example_table(group, group_values, picked, decode, values), ""]
    return "\n".join(lines), readings
