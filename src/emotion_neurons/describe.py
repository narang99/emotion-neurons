"""What the units of a picked set fire on: their top prompts from a pool, labelled with categories by an LLM judge.

1. Harvest: every pool prompt goes through the model in its chat format.
   - A unit's value is read at every token of the instruction and of the template after it. The template before the
     instruction (e.g. Llama 3.1's system header) is the same in every prompt, so it is left out.
   - The unit's pole is the sign of its shift Δ_n: a unit that the target prompts push up is read at its maximum,
     one they push down at its minimum (the value times -1).
   - A prompt's score is that signed value at its strongest token. The top `top_prompts` prompts are kept, with the
     token where the unit peaks.
2. Judge: one call per unit. The judge sees the prompts in order and the peak token of each.
   - It names a few categories that cover the prompts, gives each prompt one of them, and says what stands out.
   - It does not see the unit's name, its rank or the direction, so the labels come from the prompts alone.
   - Replies are cached on disk by a hash of the request, so a rerun gives the same labels and costs nothing.
3. Report: a table in the format of the paper (rank, unit, categories, what stands out), then the prompts per unit.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import torch
from jaxtyping import Float, Int
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import padded
from .behaviours.refusal import REPLY_TOKENS
from .datasets.instructions import SENTINEL
from .models import ModelAdapter, decoder_layers, writer_projection
from .models.hooks import forward_until_stop, hooks, raise_stop, store_input
from .openrouter import JudgeRefused, ask_json
from .pool import Block, offsets, unit_name, writer_of


class Firing(BaseModel):
    prompt: str
    source: str
    value: float
    peak_token: str


class UnitFirings(BaseModel):
    rank: int
    unit: dict
    shift: float
    pole: int
    firings: list[Firing]


class UnitLabels(BaseModel):
    categories: list[str]
    prompt_categories: list[str]
    stands_out: str


def template_prefix_length(tokenizer: PreTrainedTokenizerBase, adapter: ModelAdapter) -> int:
    """How many tokens the chat template puts before the instruction."""
    prompt = adapter.chat_prompt(tokenizer, SENTINEL)
    prefix = prompt.split(SENTINEL, 1)[0]
    return len(tokenizer(prefix, add_special_tokens=False)["input_ids"])


def chat_ids(tokenizer, adapter: ModelAdapter, prompt: str, max_length: int) -> list[int]:
    """The prompt in chat format; a long instruction is cut so the template after it stays whole."""
    ids = tokenizer(adapter.chat_prompt(tokenizer, prompt), add_special_tokens=False)["input_ids"]
    if len(ids) <= max_length:
        return ids
    text = tokenizer.decode(tokenizer(prompt, add_special_tokens=False)["input_ids"][: max_length // 2])
    return tokenizer(adapter.chat_prompt(tokenizer, text), add_special_tokens=False)["input_ids"]


class Harvest:
    """The strongest prompts of chosen units over a pool, in one pass per batch for all units."""

    def __init__(self, model: PreTrainedModel, adapter: ModelAdapter, tokenizer, blocks: list[Block]):
        self.model, self.adapter, self.tokenizer, self.blocks = model, adapter, tokenizer, blocks
        self.starts = dict(zip(blocks, offsets(blocks)))

    def block_of(self, flat: int) -> tuple[Block, int]:
        name = unit_name(flat, self.blocks)
        block = next(b for b in self.blocks if b.writer == name["writer"] and b.layer == name["layer"])
        return block, int(name["neuron"])

    @torch.no_grad()
    def scores_of_ids(
        self, all_ids: list[list[int]], units: list[int], signs: list[int], batch_size: int, skip: int | list[int]
    ) -> tuple[Float[Tensor, "text unit"], Int[Tensor, "text unit"]]:
        """Per text and unit: the signed value at the strongest token from token `skip` on, and that token's position.

        - `skip` is one number for every text, or one per text (e.g. where each reply starts).
        """
        skips = skip if isinstance(skip, list) else [skip] * len(all_ids)
        located = [self.block_of(u) for u in units]
        blocks = sorted({b for b, _ in located}, key=lambda b: (b.layer, b.writer))
        store: dict[Block, Tensor] = {}
        handles = [
            writer_projection(self.adapter, self.model, writer_of(b.writer), b.layer).register_forward_pre_hook(
                store_input(store, b)
            )
            for b in blocks
        ]
        last_layer = max(b.layer for b in blocks)
        handles.append(decoder_layers(self.model)[last_layer].register_forward_hook(raise_stop))
        sign = torch.tensor(signs, dtype=torch.float32)
        best, where = [], []
        with hooks(handles):
            for start in range(0, len(all_ids), batch_size):
                ids, mask = padded(all_ids[start : start + batch_size], self.tokenizer.pad_token_id)
                forward_until_stop(self.model, ids.to(self.model.device), mask.to(self.model.device))
                values = torch.stack([store[b][..., n].float().cpu() for b, n in located], -1) * sign
                readable = mask.bool().clone()
                for j, s in enumerate(skips[start : start + batch_size]):
                    readable[j, :s] = False
                values = values.masked_fill(~readable[..., None], -float("inf"))
                top = values.max(1)
                best.append(top.values)
                where.append(top.indices)
        return torch.cat(best), torch.cat(where)

    def scores(
        self, prompts: list[str], units: list[int], signs: list[int], batch_size: int, max_length: int
    ) -> tuple[Float[Tensor, "prompt unit"], Int[Tensor, "prompt unit"], list[list[int]]]:
        """`scores_of_ids` for prompts in chat format, read from the instruction on."""
        skip = template_prefix_length(self.tokenizer, self.adapter)
        all_ids = [chat_ids(self.tokenizer, self.adapter, p, max_length) for p in prompts]
        best, where = self.scores_of_ids(all_ids, units, signs, batch_size, skip)
        return best, where, all_ids

    def firings(
        self,
        prompts: list[str],
        sources: list[str],
        units: list[int],
        signs: list[int],
        top: int,
        batch_size: int,
        max_length: int,
    ) -> list[list[Firing]]:
        best, where, all_ids = self.scores(prompts, units, signs, batch_size, max_length)
        out = []
        for u in range(len(units)):
            order = best[:, u].argsort(descending=True)[:top].tolist()
            out.append(
                [
                    Firing(
                        prompt=prompts[i],
                        source=sources[i],
                        value=float(best[i, u]),
                        peak_token=self.tokenizer.decode([all_ids[i][int(where[i, u])]]),
                    )
                    for i in order
                ]
            )
        return out


JUDGE_SYSTEM = """You describe what a set of prompts has in common. The prompts were chosen because one internal unit of
a language model responds strongly to them; each comes with the token where the response peaks.
1. Name 2 to 8 short categories (a few words each, e.g. "weapons and explosives", "fraud and scams",
   "benign coding requests") that together cover the prompts. Be specific about the topic or kind of request.
2. Give each prompt exactly one of your categories, in order.
3. In one sentence, say what stands out: e.g. a shared theme, harmful against benign, or a pattern in the peak tokens.
Answer with a JSON object only:
{"categories": [...], "prompt_categories": [...], "stands_out": "..."}"""


def judge_request(firings: list[Firing], max_chars: int = 500) -> str:
    rows = [f"{i + 1}. [peak token: {f.peak_token!r}] {f.prompt[:max_chars]}" for i, f in enumerate(firings)]
    return "\n".join(rows)


WITHHELD = "withheld (the judge refused it)"


class CachedJudge:
    """The judge's labels for one unit's firings, cached on disk by a hash of the request.

    - A reply is checked before it is cached: one category name per prompt (`well_formed`). Otherwise the judge is
      asked again with the count, and names rather than numbers, stated in the request.
    - When the judge refuses a request (some top prompts are explicit harmful requests), the prompts are split in
      halves, each judged apart, down to single prompts. A single prompt it refuses gets the category `WITHHELD`.
      - The halves name their own categories, so a unit judged in parts can have more than 8, and two remarks.
    """

    def __init__(self, model: str, cache_dir: Path, system: str = JUDGE_SYSTEM):
        self.model, self.cache_dir, self.system = model, cache_dir, system
        cache_dir.mkdir(parents=True, exist_ok=True)

    def cached(self, request: str, ask: Callable[[], dict]) -> dict:
        key = hashlib.sha256(f"{self.model}\n{self.system}\n{request}".encode()).hexdigest()[:24]
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            path.write_text(json.dumps(ask(), indent=1))
        return json.loads(path.read_text())

    def ask_checked(self, firings: list[Firing]) -> dict:
        request = judge_request(firings)
        note = (
            f"\n\nThere are exactly {len(firings)} prompts: give exactly {len(firings)} prompt_categories, each one the"
            " name of a category (a string), not its number."
        )
        for extra in ("", note):
            reply = ask_json(self.model, self.system, request + extra, max_tokens=REPLY_TOKENS)
            if well_formed(reply, len(firings)):
                return reply
        raise ValueError(f"the judge gave no well-formed labels for {len(firings)} prompts: {reply}")

    def judged(self, firings: list[Firing]) -> dict:
        """The judge's reply, or {"refused": true}."""

        def ask() -> dict:
            try:
                return self.ask_checked(firings)
            except JudgeRefused:
                return {"refused": True}

        return self.cached(judge_request(firings), ask)

    def labels(self, firings: list[Firing]) -> UnitLabels:
        reply = self.judged(firings)
        if not reply.get("refused"):
            return UnitLabels.model_validate(reply)
        if len(firings) == 1:
            return UnitLabels(categories=[WITHHELD], prompt_categories=[WITHHELD], stands_out="")
        half = len(firings) // 2
        return merged(self.labels(firings[:half]), self.labels(firings[half:]))


def well_formed(reply: dict, n_prompts: int) -> bool:
    """One category name per prompt. Haiku once gave category numbers (1, 2, 3) instead of names."""
    try:
        labels = UnitLabels.model_validate(reply)
    except ValueError:
        return False
    return len(labels.prompt_categories) == n_prompts


def merged(first: UnitLabels, second: UnitLabels) -> UnitLabels:
    """Labels of two halves judged apart: their categories, in order, and both remarks."""
    categories = list(dict.fromkeys(first.categories + second.categories))
    remarks = [r for r in (first.stands_out, second.stands_out) if r]
    return UnitLabels(
        categories=categories,
        prompt_categories=first.prompt_categories + second.prompt_categories,
        stands_out=" / ".join(remarks),
    )


def unit_label(unit: dict) -> str:
    return f"{unit['writer']} L{unit['layer']} #{unit['neuron']}"


def table_cell(text: str) -> str:
    """A judge's text in one markdown cell: chat-template tokens such as `<|assistant|>` hold a `|`."""
    return text.replace("|", "/").replace("\n", " ")


def report_table(units: list[UnitFirings], labels: list[UnitLabels]) -> str:
    lines = ["| rank | unit | pole | categories in its top prompts | what stands out |", "|---|---|---|---|---|"]
    for u, lab in zip(units, labels):
        pole = "high" if u.pole > 0 else "low"
        lines.append(
            f"| {u.rank} | {unit_label(u.unit)} | {pole} | {table_cell(', '.join(lab.categories))} | {table_cell(lab.stands_out)} |"
        )
    return "\n".join(lines)


def report_prompts(units: list[UnitFirings], labels: list[UnitLabels], max_chars: int = 300) -> str:
    sections = []
    for u, lab in zip(units, labels):
        rows = [
            f"### Rank {u.rank}: {unit_label(u.unit)}",
            "",
            "| value | peak token | category | source | prompt |",
            "|---|---|---|---|---|",
        ]
        for f, c in zip(u.firings, lab.prompt_categories):
            text = f.prompt[:max_chars].replace("|", "/").replace("\n", " ")
            token = table_cell(f.peak_token.strip() or repr(f.peak_token))
            rows.append(f"| {f.value:.2f} | `{token}` | {table_cell(c)} | {f.source} | {text} |")
        sections.append("\n".join(rows))
    return "\n\n".join(sections)
