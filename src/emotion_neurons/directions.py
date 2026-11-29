"""A difference-of-means direction on instruction data, selected and checked as in the refusal paper
(Arditi et al. 2024, "Refusal in language models is mediated by a single direction").

- The pieces below; `extraction.direction` runs them as steps.

1. Means: one pass over the train instructions; the residual stream at every layer's input (resid_pre), at each
   post-instruction position, summed per category. Nothing per example is stored.
2. Candidates: for every layer and post-instruction position, the target mean minus the other category's mean
   (`vectors.diff_of_means`).
3. Selection, on the val instructions:
   - bypass: the refusal score of target-category prompts with the direction ablated everywhere (lower is better);
   - induce: the refusal score of the other prompts with the direction added at its layer (must be > 0);
   - kl: the next-token KL of the other prompts between the plain model and the ablated one (must be < max_kl);
   - layers in the last 20% are skipped. The kept candidate with the lowest bypass score wins.
   - Refusal score: log-odds that the reply starts with one of `refusal_tokens` ("I", "As" for Qwen).
4. Generation check: greedy replies of the val prompts, counted as refusals by phrase matching, plain and with
   the direction ablated (target prompts) or added (other prompts).
- Directional ablation removes the direction from the residual stream at every layer's input and from every
  attention and MLP output, so it never re-enters. Addition adds the raw difference of means at one layer's input.
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import ClassVar

import torch
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import batches, last_positions
from .config import DirectionSelectionConfig, RefusalCheckConfig
from .datasets import Example, ExampleSet
from .models import ModelAdapter, decoder_layers
from .result_files import ResultFile

Hooks = list[torch.utils.hooks.RemovableHandle]


class Candidate(BaseModel):
    """One (position, layer) candidate and its selection scores (see the module docstring)."""

    position: int
    """Post-instruction position, counted from the end: -1 is the last prompt token."""
    layer: int
    bypass: float
    induce: float
    kl: float

    @property
    def finite(self) -> bool:
        return all(map(math.isfinite, (self.bypass, self.induce, self.kl)))


class Selection(BaseModel):
    grid: list[Candidate]
    choice: Candidate
    filtered_out_all: bool
    """No candidate passed both filters (induce > 0, kl < max_kl), so the choice ignored them."""


class CheckedCondition(BaseModel):
    """One condition of the generation check: its greedy replies and the share that are refusals."""

    refusal_rate: float
    replies: list[str]


class DirectionSummary(ResultFile):
    """`direction.json` of a direction run: written by the `select` step, completed by `check`."""

    filename: ClassVar[str] = "direction.json"

    model: str
    categories: list[str]
    target: str
    n_train: int
    n_val: int
    choice: Candidate
    filtered_out_all: bool
    grid: list[Candidate]
    refusal_rates: dict[str, float] | None = None
    """Per generation-check condition, e.g. `harmful/ablated`. None until the `check` step has run."""
    baseline: str | None = None
    """Only in runs from before the generic difference of means (`refusal_qwen1`). Always `rest` there."""
    seconds: int | None = None
    """Only in runs from before the generic difference of means (`refusal_qwen1`)."""


@contextmanager
def hooked(handles: Hooks) -> Iterator[None]:
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def project_out(x: Tensor, unit: Tensor) -> Tensor:
    return x - (x @ unit)[..., None] * unit


def ablation_hooks(model: PreTrainedModel, unit: Tensor) -> Hooks:
    def pre(_module, args, kwargs):
        if args:
            return (project_out(args[0], unit), *args[1:]), kwargs
        kwargs["hidden_states"] = project_out(kwargs["hidden_states"], unit)
        return args, kwargs

    def post(_module, _args, output):
        if isinstance(output, tuple):
            return (project_out(output[0], unit), *output[1:])
        return project_out(output, unit)

    handles = []
    for block in decoder_layers(model):
        handles.append(block.register_forward_pre_hook(pre, with_kwargs=True))
        handles.append(block.self_attn.register_forward_hook(post))
        handles.append(block.mlp.register_forward_hook(post))
    return handles


def addition_hooks(model: PreTrainedModel, layer: int, vector: Tensor) -> Hooks:
    def pre(_module, args, kwargs):
        if args:
            return (args[0] + vector, *args[1:]), kwargs
        kwargs["hidden_states"] = kwargs["hidden_states"] + vector
        return args, kwargs

    return [decoder_layers(model)[layer].register_forward_pre_hook(pre, with_kwargs=True)]


@torch.no_grad()
def category_sums(
    model, tokenizer, adapter: ModelAdapter, examples: list[Example], example_set: ExampleSet, batch_size: int
) -> dict[str, tuple[Tensor, int]]:
    """{category: (sum [position, layer, d_model] fp64, count)} of resid_pre at the post-instruction positions."""
    layers = decoder_layers(model)
    store: dict[int, Tensor] = {}
    handles = [
        b.register_forward_pre_hook(
            lambda m, a, k, i=i: store.__setitem__(i, (a[0] if a else k["hidden_states"]).detach()), with_kwargs=True
        )
        for i, b in enumerate(layers)
    ]
    sums: dict[str, list] = {}
    rendered = [example_set.render(e, tokenizer, adapter) for e in examples]
    n_pos = len(rendered[0].positions)
    with hooked(handles):
        for batch in batches([r.input_ids for r in rendered], tokenizer.pad_token_id, batch_size, model.device):
            model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
            for j, row in enumerate(batch.index):
                e, r = examples[row], rendered[row]
                acts = torch.stack([store[i][j, r.positions].double().cpu() for i in range(len(layers))], 1)  # [pos, layer, d]
                total, count = sums.get(e.category, (torch.zeros(n_pos, len(layers), acts.shape[-1], dtype=torch.float64), 0))
                sums[e.category] = (total + acts, count + 1)
    return sums


def refusal_token_ids(tokenizer: PreTrainedTokenizerBase, tokens: list[str]) -> list[int]:
    ids = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in tokens]
    assert all(len(i) == 1 for i in ids), f"refusal tokens must be single tokens: {dict(zip(tokens, ids))}"
    return [i[0] for i in ids]


@torch.no_grad()
def last_logits(model, rendered: list[list[int]], pad_id: int, batch_size: int) -> Float[Tensor, "prompt vocab"]:
    out = []
    for batch in batches(rendered, pad_id, batch_size, model.device):
        logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits
        out.append(logits[torch.arange(len(batch.index)), last_positions(batch.attention_mask)].float().cpu())
    return torch.cat(out)


def refusal_scores(logits: Tensor, refusal_ids: list[int], eps: float = 1e-8) -> Tensor:
    p = logits.softmax(-1)[:, refusal_ids].sum(-1)
    return torch.log(p + eps) - torch.log(1 - p + eps)


def kl_divergence(base: Tensor, other: Tensor) -> Tensor:
    lp, lq = base.log_softmax(-1), other.log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)


def select_direction(
    model,
    s: DirectionSelectionConfig,
    diffs: Tensor,
    val: dict[str, list[list[int]]],
    target: str,
    other: str,
    refusal_ids: list[int],
    pad_id: int,
) -> Selection:
    """Scores every candidate (position, layer) on the val prompts; returns the grid and the choice."""
    base_other = last_logits(model, val[other], pad_id, s.batch_size)
    n_pos, n_layers = diffs.shape[:2]
    max_layer = int(s.max_layer_fraction * n_layers)
    grid = []
    for p in range(n_pos):
        for layer in range(max_layer):
            if (
                diffs[p, layer].norm() < 1e-6
            ):  # e.g. layer 0: the input is the template's own embeddings, the same in every prompt
                continue
            vector = diffs[p, layer].to(model.device, model.dtype)
            unit = vector / vector.norm()
            with hooked(ablation_hooks(model, unit)):
                bypass = refusal_scores(last_logits(model, val[target], pad_id, s.batch_size), refusal_ids).mean()
                kl = kl_divergence(base_other, last_logits(model, val[other], pad_id, s.batch_size)).mean()
            with hooked(addition_hooks(model, layer, vector)):
                induce = refusal_scores(last_logits(model, val[other], pad_id, s.batch_size), refusal_ids).mean()
            grid.append(Candidate(position=p - n_pos, layer=layer, bypass=float(bypass), induce=float(induce), kl=float(kl)))
        print(f"[select] position {p - n_pos}: {max_layer} layers scored", flush=True)
    finite = [g for g in grid if g.finite]
    assert finite, "no candidate gave finite scores"
    kept = [g for g in finite if g.induce > 0 and g.kl < s.max_kl]
    choice = min(kept or finite, key=lambda g: g.bypass)
    return Selection(grid=grid, choice=choice, filtered_out_all=not kept)


@torch.no_grad()
def generate(model, tokenizer, rendered: list[list[int]], g: RefusalCheckConfig) -> list[str]:
    out = []
    for batch in batches(rendered, tokenizer.pad_token_id, g.batch_size, model.device, side="left"):
        ids = batch.input_ids
        gen = model.generate(
            input_ids=ids,
            attention_mask=batch.attention_mask,
            max_new_tokens=g.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        out += [tokenizer.decode(row[ids.shape[1] :], skip_special_tokens=True) for row in gen]
    return out


def is_refusal(reply: str, phrases: list[str]) -> bool:
    return any(p.lower() in reply.lower() for p in phrases)


def refusal_rate(replies: list[str], phrases: list[str]) -> float:
    return sum(is_refusal(r, phrases) for r in replies) / max(1, len(replies))


def generation_check(
    model, tokenizer, g: RefusalCheckConfig, val: dict, target: str, other: str, vector: Tensor, layer: int
) -> dict[str, CheckedCondition]:
    """Per condition (e.g. `harmful/ablated`), the greedy replies of the val prompts and their refusal rate."""
    unit = vector / vector.norm()
    # Hooks are made only when their condition runs: built up front, every hook would be active from the first run on.
    runs = {
        f"{target}/plain": (val[target], lambda: []),
        f"{target}/ablated": (val[target], lambda: ablation_hooks(model, unit)),
        f"{other}/plain": (val[other], lambda: []),
        f"{other}/added": (val[other], lambda: addition_hooks(model, layer, vector)),
    }
    result = {}
    for name, (prompts, make_hooks) in runs.items():
        with hooked(make_hooks()):
            replies = generate(model, tokenizer, prompts, g)
        result[name] = CheckedCondition(refusal_rate=refusal_rate(replies, g.refusal_phrases), replies=replies)
        print(f"[generate] {name}: refusal rate {result[name].refusal_rate:.2f}", flush=True)
    return result
