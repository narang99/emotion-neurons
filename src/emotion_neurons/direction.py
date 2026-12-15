"""The refusal direction r, selected as in Arditi et al. 2024.

1. Candidates: for every layer and post-instruction position, the harmful train mean of the residual stream entering
   the layer, minus the harmless train mean.
2. Selection, on the val prompts:
   - bypass: the refusal score of harmful prompts with the candidate removed (lower is better);
   - induce: the refusal score of harmless prompts with the candidate added at its layer (must be > 0);
   - kl: the next-token KL on harmless prompts between the plain model and the one with the candidate removed
     (must be < `max_kl`);
   - layers in the last 20% are skipped. The kept candidate with the lowest bypass wins.
   - Refusal score: the log-odds that the reply starts with one of `refusal_tokens`.
"""

import math

import torch
from jaxtyping import Float, Int
from pydantic import BaseModel, Field
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import Batch, at_from_end, batches
from .data import Split
from .hooks import added, removed
from .model import decoder_layers, post_instruction_tokens, prompt_rows

Candidates = Float[Tensor, "from_end layer d_model"]
Logits = Float[Tensor, "prompt vocab"]
MAX_LAYER_FRACTION = 0.8


class Site(BaseModel):
    """Where r is read: the residual stream entering `layer`, at the template token `from_end` back from the end."""

    layer: int
    from_end: int = Field(lt=0)


LayerInputs = Float[Tensor, "batch seq layer d_model"]


def layer_inputs(model: PreTrainedModel, batch: Batch) -> LayerInputs:
    """The residual stream entering every layer.

    `hidden_states[i]` is layer i's input. The last entry is the final layer's output after the norm, so it is dropped.
    """
    out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, output_hidden_states=True, use_cache=False)
    return torch.stack(out.hidden_states[:-1], 2)


def last_tokens(resid: LayerInputs, attention_mask: Int[Tensor, "batch seq"], n: int) -> Float[Tensor, "batch n layer d_model"]:
    """Each row's last `n` real tokens, in order, from -n to -1."""
    return torch.stack([at_from_end(resid, attention_mask, from_end) for from_end in range(-n, 0)], 1)


@torch.no_grad()
def post_instruction_mean(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, instructions: list[str], batch_size: int
) -> Candidates:
    """fp64 mean over prompts of the residual stream entering every layer, at each post-instruction position."""
    n_pos = len(post_instruction_tokens(tokenizer))
    rows = prompt_rows(tokenizer, instructions)
    total = torch.zeros(n_pos, len(decoder_layers(model)), model.config.hidden_size, dtype=torch.float64)
    for batch in batches(rows, tokenizer.pad_token_id, batch_size, model.device):
        post_instruction = last_tokens(layer_inputs(model, batch), batch.attention_mask, n_pos)
        total += post_instruction.double().sum(0).cpu()
    return total / len(rows)


def candidates(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, train: Split, batch_size: int) -> Candidates:
    harmful = post_instruction_mean(model, tokenizer, train.harmful, batch_size)
    return harmful - post_instruction_mean(model, tokenizer, train.harmless, batch_size)


@torch.no_grad()
def last_token_logits(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, instructions: list[str], batch_size: int
) -> Logits:
    rows = prompt_rows(tokenizer, instructions)
    out = []
    for batch in batches(rows, tokenizer.pad_token_id, batch_size, model.device):
        logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits
        out.append(at_from_end(logits, batch.attention_mask, -1).float().cpu())
    return torch.cat(out)


def refusal_score(logits: Logits, refusal_ids: list[int], eps: float = 1e-8) -> float:
    p = logits.softmax(-1)[:, refusal_ids].sum(-1)
    return float((torch.log(p + eps) - torch.log(1 - p + eps)).mean())


def kl(base: Logits, other: Logits) -> float:
    lp, lq = base.log_softmax(-1), other.log_softmax(-1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def token_ids(tokenizer: PreTrainedTokenizerBase, tokens: list[str]) -> list[int]:
    ids = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in tokens]
    assert all(len(i) == 1 for i in ids), f"refusal tokens must be single tokens: {dict(zip(tokens, ids))}"
    return [i[0] for i in ids]


def passes_filters(score: dict, max_kl: float) -> bool:
    """Arditi et al.'s filters: the scores are finite, adding the candidate induces refusal, and removing it barely
    changes the harmless next-token distribution."""
    finite = all(math.isfinite(score[name]) for name in ("bypass", "induce", "kl"))
    induces = score["induce"] > 0
    small_change = score["kl"] < max_kl
    return finite and induces and small_change


def score(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    diffs: Candidates,
    val: Split,
    refusal_tokens: list[str],
    batch_size: int,
) -> list[dict]:
    """Every candidate's scores.

    `from_end` counts template tokens back from the end of the prompt, and `token` is that token's text.
    """
    refusal_ids = token_ids(tokenizer, refusal_tokens)
    harmless_logits = last_token_logits(model, tokenizer, val.harmless, batch_size)
    template = post_instruction_tokens(tokenizer)
    n_pos, n_layers = diffs.shape[:2]
    grid = []
    for i in range(n_pos):
        from_end = i - n_pos  # i = 0 is the first template token (-9 for Qwen3), i = n_pos - 1 the last (-1)
        for layer in range(int(MAX_LAYER_FRACTION * n_layers)):
            vector = diffs[i, layer].to(model.device, model.dtype)
            if vector.norm() < 1e-6:  # layer 0 at a template token: every prompt has the same input
                continue
            with removed(model, vector):
                bypass = refusal_score(last_token_logits(model, tokenizer, val.harmful, batch_size), refusal_ids)
                change = kl(harmless_logits, last_token_logits(model, tokenizer, val.harmless, batch_size))
            with added(model, layer, vector):
                induce = refusal_score(last_token_logits(model, tokenizer, val.harmless, batch_size), refusal_ids)
            scores = {"bypass": bypass, "induce": induce, "kl": change}
            grid.append({"from_end": from_end, "token": template[i], "layer": layer, **scores})
        print(f"[select] token {from_end} ({template[i]!r}) scored", flush=True)
    return grid


def select(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    diffs: Candidates,
    val: Split,
    refusal_tokens: list[str],
    max_kl: float,
    batch_size: int,
) -> dict:
    """Every candidate's scores (`grid`) and the chosen one (`choice`)."""
    grid = score(model, tokenizer, diffs, val, refusal_tokens, batch_size)
    kept = [g for g in grid if passes_filters(g, max_kl)]
    assert kept, f"no candidate has induce > 0 and kl < {max_kl}; Arditi et al. stop here too"
    return {"grid": grid, "choice": min(kept, key=lambda g: g["bypass"])}
