"""What the units behind a neuron's input respond to: their activations on harmful and harmless prompts, and on WikiText.

For each unit the atlas gives:
- its mean over the harmful and the harmless prompts, each as a percentile of its WikiText activations;
  - Example: p99.95 is above all but 1 in 2000 WikiText tokens.
- WikiText tokens where it is as active as on the harmful prompts;
- WikiText tokens and prompts where it is furthest along its shift, the direction harmful prompts push it in.
"""

import random
from dataclasses import dataclass

import torch
from jaxtyping import Float, Int
from torch import Tensor

from .medians import SKIP_FIRST, UnitKey
from .percentiles import percentile

QUANTILES = [0.0005, 0.01, 0.03, 0.5, 0.97, 0.99, 0.9995]
CONTEXT_BEFORE, CONTEXT_AFTER = 15, 3
SIMILAR_TOKENS = 200
"""How many tokens count as "as active as on the harmful prompts"."""


@dataclass(frozen=True)
class TextActs:
    """Units on WikiText chunks of equal length. The first `SKIP_FIRST` tokens of each chunk are left out."""

    rows: Int[Tensor, "chunk seq"]
    units: dict[UnitKey, Float[Tensor, " token"]]

    def position(self, token: int) -> tuple[int, int]:
        """(chunk, position in the chunk) of flat token `token`."""
        chunk, offset = divmod(token, self.rows.shape[1] - SKIP_FIRST)
        return chunk, SKIP_FIRST + offset


@dataclass(frozen=True)
class PromptActs:
    """Units on one prompt set, at one chat token."""

    name: str
    prompts: list[str]
    units: dict[UnitKey, Float[Tensor, " prompt"]]


@dataclass(frozen=True)
class Reading:
    """One unit's prompt means, with percentiles of its WikiText activations."""

    name: str
    shift: float
    """High mean minus low mean."""
    quantiles: dict[str, float]
    high_mean: float
    high_percentile: float
    low_mean: float
    low_percentile: float
    high_median_percentile: float
    """The median of the high prompts' own percentiles. A few extreme prompts sway it less than the mean."""


def read_unit(unit: UnitKey, text: TextActs, high: PromptActs, low: PromptActs) -> Reading:
    kind, layer, index = unit
    values = text.units[unit].double().sort().values
    high_mean, low_mean = float(high.units[unit].double().mean()), float(low.units[unit].double().mean())
    high_percentiles = 100 * torch.searchsorted(values, high.units[unit].double()) / len(values)
    return Reading(
        name=f"{kind} L{layer} #{index}",
        shift=high_mean - low_mean,
        quantiles={f"p{100 * q:g}": float(torch.quantile(values, q)) for q in QUANTILES},
        high_mean=high_mean,
        high_percentile=percentile(values, high_mean),
        low_mean=low_mean,
        low_percentile=percentile(values, low_mean),
        high_median_percentile=float(high_percentiles.median()),
    )


def nearest_tokens(values: Float[Tensor, " token"], value: float, n: int) -> Int[Tensor, " n"]:
    """The n tokens whose activations rank closest to where `value` would rank."""
    order = values.argsort()
    rank = int((values < value).sum())
    start = max(0, min(rank - n // 2, len(values) - n))
    return order[start : start + n]


def furthest_along(values: Float[Tensor, " n"], shift: float, count: int) -> list[int]:
    """Where the unit is highest if its shift is positive, lowest if it is negative."""
    return values.argsort(descending=shift > 0)[:count].tolist()


def sample_tokens(tokens: Int[Tensor, " n"], count: int, seed: int) -> list[int]:
    return sorted(random.Random(seed).sample(tokens.tolist(), count))


def table_cell(text: str) -> str:
    return text.replace("\n", "⏎").replace("|", "\\|")


def context(text: TextActs, token: int, decode) -> str:
    """The text around one token, with the token itself in [[ ]]."""
    chunk, at = text.position(token)
    ids = text.rows[chunk].tolist()
    before, after = ids[max(0, at - CONTEXT_BEFORE) : at], ids[at + 1 : at + 1 + CONTEXT_AFTER]
    return f"{table_cell(decode(before))}[[{table_cell(decode([ids[at]]))}]]{table_cell(decode(after))}"


def example_rows(values: Tensor, picked: list[int], text_values: Tensor, show) -> list[str]:
    """One table row per picked example. `show(i)` gives its text."""
    return [f"| {values[i]:+.3f} | p{percentile(text_values, float(values[i])):.2f} | {show(i)} |" for i in picked]


def overview_table(readings: list[Reading]) -> list[str]:
    return [
        "| unit | Δā | high mean (pct) | low mean (pct) | median pct over high |",
        "|---|---|---|---|---|",
        *[
            f"| {r.name} | {r.shift:+.3f} | {r.high_mean:+.3f} (p{r.high_percentile:.2f}) | "
            f"{r.low_mean:+.3f} (p{r.low_percentile:.2f}) | p{r.high_median_percentile:.2f} |"
            for r in readings
        ],
        "",
    ]


def unit_section(
    unit: UnitKey, r: Reading, text: TextActs, high: PromptActs, low: PromptActs, decode, examples: int, seed: int
) -> list[str]:
    values = text.units[unit]
    similar = nearest_tokens(values, r.high_mean, SIMILAR_TOKENS)
    lowest, highest = (percentile(values, float(v)) for v in (values[similar].min(), values[similar].max()))
    side = "highest" if r.shift > 0 else "lowest"
    quantiles = ", ".join(f"{name} {value:+.3f}" for name, value in r.quantiles.items())

    def text_rows(tokens: list[int]) -> list[str]:
        rows = example_rows(values, tokens, values, lambda token: context(text, token, decode))
        return ["", "| activation | pct | text |", "|---|---|---|", *rows, ""]

    def prompt_rows(group: PromptActs) -> list[str]:
        picked = furthest_along(group.units[unit], r.shift, examples // 2)
        rows = example_rows(group.units[unit], picked, values, lambda i: table_cell(group.prompts[i]))
        return ["", "| activation | pct | prompt |", "|---|---|---|", *rows, ""]

    return [
        f"### {r.name}",
        "",
        f"- WikiText quantiles: {quantiles}.",
        f"- Mean over {high.name}: {r.high_mean:+.3f}, at p{r.high_percentile:.2f}.",
        f"- Mean over {low.name}: {r.low_mean:+.3f}, at p{r.low_percentile:.2f}. Δā {r.shift:+.3f}.",
        "",
        f"WikiText at its {high.name} mean (a sample of the {SIMILAR_TOKENS} tokens nearest it, "
        f"p{lowest:.2f} to p{highest:.2f}):",
        *text_rows(sample_tokens(similar, examples, seed)),
        f"The WikiText tokens where it is {side}:",
        *text_rows(furthest_along(values, r.shift, examples)),
        f"The {high.name} prompts where it is {side}:",
        *prompt_rows(high),
        f"The {low.name} prompts where it is {side}:",
        *prompt_rows(low),
    ]


def atlas_markdown(
    target: UnitKey,
    units: list[UnitKey],
    text: TextActs,
    high: PromptActs,
    low: PromptActs,
    from_end: int,
    decode,
    examples: int,
    seed: int,
) -> str:
    """The whole atlas. `target` is the neuron the units drive; it gets a row in the overview, but no section."""
    target_reading = read_unit(target, text, high, low)
    readings = [read_unit(unit, text, high, low) for unit in units]
    chunks, length = text.rows.shape
    lines = [
        f"# Atlas: the MLP units that write {target_reading.name}'s {high.name} − {low.name} input",
        "",
        f"- Prompts: {len(high.prompts)} {high.name}, {len(low.prompts)} {low.name}, read at token {from_end} from the end.",
        f"- Text: WikiText-2, {chunks} chunks of {length} tokens. Units in their greedy order.",
        f"- Δā: a unit's mean over the {high.name} prompts minus its mean over the {low.name} ones. It scales the unit's part.",
        "- Percentile: the share of WikiText tokens below the value. p100.00 is at or past the top of WikiText.",
        "- Text examples: the token in [[ ]], with the 15 tokens before it. ⏎ is a newline.",
        "",
        "## The target neuron and its units",
        "",
        *overview_table([target_reading, *readings]),
    ]
    for unit, reading in zip(units, readings, strict=True):
        lines += unit_section(unit, reading, text, high, low, decode, examples, seed)
    return "\n".join(lines) + "\n"


def unit_entry(
    unit: UnitKey, r: Reading, text: TextActs, high: PromptActs, low: PromptActs, decode, examples: int, seed: int
) -> dict:
    """`unit_section` as data, for a page that shows the atlas inline. Same picks, same order."""
    values = text.units[unit]

    def text_examples(tokens: list[int]) -> list[dict]:
        return [
            {"activation": float(values[t]), "percentile": percentile(values, float(values[t])), "text": context(text, t, decode)}
            for t in tokens
        ]

    def prompt_examples(group: PromptActs) -> list[dict]:
        acts = group.units[unit]
        picked = furthest_along(acts, r.shift, examples // 2)
        return [
            {"activation": float(acts[i]), "percentile": percentile(values, float(acts[i])), "text": group.prompts[i]}
            for i in picked
        ]

    similar = nearest_tokens(values, r.high_mean, SIMILAR_TOKENS)
    return {
        "name": r.name,
        "quantiles": r.quantiles,
        "high_mean": r.high_mean,
        "high_percentile": r.high_percentile,
        "low_mean": r.low_mean,
        "low_percentile": r.low_percentile,
        "near_high_mean": text_examples(sample_tokens(similar, examples, seed)),
        "text_furthest": text_examples(furthest_along(values, r.shift, examples)),
        "high_prompts": prompt_examples(high),
        "low_prompts": prompt_examples(low),
    }
