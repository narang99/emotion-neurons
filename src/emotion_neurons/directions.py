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
- Removal (`removal_hooks`), one of two kinds (`config.Removal`):
  - `project`, the paper's: the direction is projected out of the stream at every layer's input and every write.
  - `site_edit`: at the site layer's input only, the stream's projection on the direction is set to the other
    category's mean projection there (affine concept editing, Marshall et al. 2024), at every token.
    - Gemma-4-12B breaks under `project` for any direction, a random one included (harmless next-token KL 20-30).
      Its stream has a dimension (1750) near 180 at every token in layers 16-40, and its layer scalars shrink the
      stream (0.005 after layer 11). An edit at one layer keeps the KL near 0.03 (branch archive-models-2026-12-03, issue #123).
- Directional ablation removes the direction from the residual stream at every layer's input and from every
  attention and MLP write, so it never re-enters. With post-norms (Gemma 4) the write is the post-norm's output
  (`models.residual`): a projection before the norm would be undone by the norm's gain. Addition adds the raw difference of means at one layer's input.
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import NamedTuple

import torch
from jaxtyping import Float, Int
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import batches, last_positions
from .config import DirectionSelectionConfig, RefusalCheckConfig, Removal
from .datasets import Example, ExampleSet
from .models import ModelAdapter, decoder_layers
from .models.residual import write_modules

Hooks = list[torch.utils.hooks.RemovableHandle]
ResidPre = Float[Tensor, "batch seq d_model"]
PositionActs = Float[Tensor, "position layer d_model"]
CategorySum = tuple[PositionActs, int]  # (fp64 sum over the category's prompts, number of prompts)
Candidates = Float[Tensor, "position layer d_model"]  # one difference of means per post-instruction position and layer
TokenIds = list[int]
PromptsByCategory = dict[str, list[TokenIds]]
Vector = Float[Tensor, " d_model"]
Residual = Float[Tensor, "... d_model"]
LastTokenLogits = Float[Tensor, "prompt vocab"]
PerPrompt = Float[Tensor, " prompt"]


@contextmanager
def hooked(handles: Hooks) -> Iterator[None]:
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def project_out(x: Residual, unit: Vector) -> Residual:
    return x - (x @ unit)[..., None] * unit


def ablation_hooks(model: PreTrainedModel, unit: Vector, layers: list[int] | None = None) -> Hooks:
    """r projected out of the input and both writes of `layers` (every layer by default), as Arditi et al. do."""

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
    blocks = decoder_layers(model)
    for block in blocks if layers is None else [blocks[i] for i in layers]:
        handles.append(block.register_forward_pre_hook(pre, with_kwargs=True))
        handles += [module.register_forward_hook(post) for module in write_modules(block)]
    return handles


def site_edit_hooks(model: PreTrainedModel, layer: int, unit: Vector, reference: float) -> Hooks:
    def pre(_module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        y = (x.float() - ((x.float() @ unit.float()) - reference)[..., None] * unit.float()).to(x.dtype)
        if args:
            return (y, *args[1:]), kwargs
        kwargs["hidden_states"] = y
        return args, kwargs

    return [decoder_layers(model)[layer].register_forward_pre_hook(pre, with_kwargs=True)]


class SiteReference(NamedTuple):
    """Where a `site_edit` acts, and the other category's mean stream there."""

    layer: int
    other_mean: Vector


def removal_hooks(model: PreTrainedModel, removal: Removal, vector: Vector, site: SiteReference | None = None) -> Hooks:
    unit = (vector / vector.norm()).to(model.device, model.dtype)
    match removal:
        case "project":
            return ablation_hooks(model, unit)
        case "site_project":
            assert site is not None, "site_project needs the site's layer"
            return ablation_hooks(model, unit, [site.layer])
        case "site_edit":
            assert site is not None, "site_edit needs the site's layer and the other category's mean there"
            reference = float(site.other_mean.to(unit.device).double() @ unit.double())
            return site_edit_hooks(model, site.layer, unit, reference)


def addition_hooks(model: PreTrainedModel, layer: int, vector: Vector) -> Hooks:
    def pre(_module, args, kwargs):
        if args:
            return (args[0] + vector, *args[1:]), kwargs
        kwargs["hidden_states"] = kwargs["hidden_states"] + vector
        return args, kwargs

    return [decoder_layers(model)[layer].register_forward_pre_hook(pre, with_kwargs=True)]


def last_token_addition_hooks(model: PreTrainedModel, layer: int, vector: Vector) -> Hooks:
    """Adds `vector` at the last position of every forward pass only (persona vectors' `response` steering).

    - In `model.generate` with a cache, the prompt pass gets it at the last prompt token, and every later pass at the
      new token. So every reply token is steered and the rest of the prompt is not. Rows must be left-padded.
    """

    def pre(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        steered = hidden.clone()
        steered[:, -1] += vector
        if args:
            return (steered, *args[1:]), kwargs
        kwargs["hidden_states"] = steered
        return args, kwargs

    return [decoder_layers(model)[layer].register_forward_pre_hook(pre, with_kwargs=True)]


@torch.no_grad()
def category_sums(
    model, tokenizer, adapter: ModelAdapter, examples: list[Example], example_set: ExampleSet, batch_size: int
) -> dict[str, CategorySum]:
    """resid_pre at the post-instruction positions, summed per category."""
    layers = decoder_layers(model)
    store: dict[int, ResidPre] = {}  # layer index -> resid_pre of the current batch
    handles = [
        b.register_forward_pre_hook(
            lambda m, a, k, i=i: store.__setitem__(i, (a[0] if a else k["hidden_states"]).detach()), with_kwargs=True
        )
        for i, b in enumerate(layers)
    ]
    sums: dict[str, CategorySum] = {}
    rendered = [example_set.render(e, tokenizer, adapter) for e in examples]
    counts = {len(r.positions) for r in rendered}
    assert len(counts) == 1, (
        f"category_sums needs the same number of positions per example, got {sorted(counts)}. "
        "The direction reads the post-instruction template tokens (5 on Qwen-1, 9 on Qwen3, "
        "plus instruction_positions), which every prompt shares."
    )
    n_pos = len(rendered[0].positions)
    with hooked(handles):
        for batch in batches([r.input_ids for r in rendered], tokenizer.pad_token_id, batch_size, model.device):
            model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
            for j, row in enumerate(batch.index):
                e, r = examples[row], rendered[row]
                acts: PositionActs = torch.stack([store[i][j, r.positions].double().cpu() for i in range(len(layers))], 1)
                total, count = sums.get(e.category, (torch.zeros(n_pos, len(layers), acts.shape[-1], dtype=torch.float64), 0))
                sums[e.category] = (total + acts, count + 1)
    return sums


def refusal_token_ids(tokenizer: PreTrainedTokenizerBase, tokens: list[str]) -> list[int]:
    ids = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in tokens]
    assert all(len(i) == 1 for i in ids), f"refusal tokens must be single tokens: {dict(zip(tokens, ids))}"
    return [i[0] for i in ids]


def at_last_token(
    logits: Float[Tensor, "batch seq vocab"], attention_mask: Int[Tensor, "batch seq"]
) -> Float[Tensor, "batch vocab"]:
    rows = torch.arange(logits.shape[0], device=logits.device)
    return logits[rows, last_positions(attention_mask)]


@torch.no_grad()
def logits_of_last_token(model, rendered: list[TokenIds], pad_id: int, batch_size: int) -> LastTokenLogits:
    out = []
    for batch in batches(rendered, pad_id, batch_size, model.device):
        logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits
        out.append(at_last_token(logits, batch.attention_mask).float().cpu())
    return torch.cat(out)


def refusal_scores(logits: LastTokenLogits, refusal_ids: list[int], eps: float = 1e-8) -> PerPrompt:
    p = logits.softmax(-1)[:, refusal_ids].sum(-1)
    return torch.log(p + eps) - torch.log(1 - p + eps)


def kl_divergence(base: LastTokenLogits, other: LastTokenLogits) -> PerPrompt:
    lp, lq = base.log_softmax(-1), other.log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)


def select_direction(
    model,
    s: DirectionSelectionConfig,
    diffs: Candidates,
    other_means: Candidates,
    val: PromptsByCategory,
    target: str,
    other: str,
    refusal_ids: list[int],
    pad_id: int,
) -> dict:
    """Scores every candidate (position, layer) on the val prompts; returns the grid and the choice."""
    base_other = logits_of_last_token(model, val[other], pad_id, s.batch_size)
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
            site = SiteReference(layer, other_means[p, layer])
            with hooked(removal_hooks(model, s.removal, vector, site)):
                bypass = refusal_scores(logits_of_last_token(model, val[target], pad_id, s.batch_size), refusal_ids).mean()
                kl = kl_divergence(base_other, logits_of_last_token(model, val[other], pad_id, s.batch_size)).mean()
            with hooked(addition_hooks(model, layer, vector)):
                induce = refusal_scores(logits_of_last_token(model, val[other], pad_id, s.batch_size), refusal_ids).mean()
            grid.append(
                {"position": p - n_pos, "layer": layer, "bypass": float(bypass), "induce": float(induce), "kl": float(kl)}
            )
        print(f"[select] position {p - n_pos}: {max_layer} layers scored", flush=True)
    finite = [g for g in grid if all(map(math.isfinite, (g["bypass"], g["induce"], g["kl"])))]
    assert finite, "no candidate gave finite scores"
    kept = [g for g in finite if g["induce"] > 0 and g["kl"] < s.max_kl]
    if not kept:
        by_kl = sorted(finite, key=lambda g: g["kl"])[:5]
        by_induce = sorted(finite, key=lambda g: -g["induce"])[:5]
        print(f"[select] lowest kl: {by_kl}\n[select] highest induce: {by_induce}", flush=True)
    assert kept, f"no candidate has induce > 0 and kl < {s.max_kl}; Arditi et al. stop here too, so there is no fallback"
    choice = min(kept, key=lambda g: g["bypass"])
    return {"grid": grid, "choice": choice}


@torch.no_grad()
def generate(model, tokenizer, rendered: list[TokenIds], g: RefusalCheckConfig) -> list[str]:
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
    model,
    tokenizer,
    g: RefusalCheckConfig,
    val: PromptsByCategory,
    target: str,
    other: str,
    vector: Vector,
    layer: int,
    removal: Removal,
    other_mean: Vector,
) -> dict:
    # Hooks are made only when their condition runs: built up front, every hook would be active from the first run on.
    runs = {
        f"{target}/plain": (val[target], lambda: []),
        f"{target}/ablated": (val[target], lambda: removal_hooks(model, removal, vector, SiteReference(layer, other_mean))),
        f"{other}/plain": (val[other], lambda: []),
        f"{other}/added": (val[other], lambda: addition_hooks(model, layer, vector)),
    }
    result = {}
    for name, (prompts, make_hooks) in runs.items():
        with hooked(make_hooks()):
            replies = generate(model, tokenizer, prompts, g)
        result[name] = {"refusal_rate": refusal_rate(replies, g.refusal_phrases), "replies": replies}
        print(f"[generate] {name}: refusal rate {result[name]['refusal_rate']:.2f}", flush=True)
    return result
