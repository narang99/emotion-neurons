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
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import Batch, batches, last_positions
from .data import Split
from .hooks import added, removed
from .model import decoder_layers, post_instruction_length, prompt_rows

Candidates = Float[Tensor, "position layer d_model"]
Logits = Float[Tensor, "prompt vocab"]
MAX_LAYER_FRACTION = 0.8


LayerInputs = Float[Tensor, "batch seq layer d_model"]


def layer_inputs(model: PreTrainedModel, batch: Batch) -> LayerInputs:
    """The residual stream entering every layer.

    `hidden_states[i]` is layer i's input. The last entry is the final layer's output after the norm, so it is dropped.
    """
    out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, output_hidden_states=True, use_cache=False)
    return torch.stack(out.hidden_states[:-1], 2)


def last_tokens(resid: LayerInputs, attention_mask: Int[Tensor, "batch seq"], n: int) -> Float[Tensor, "batch n layer d_model"]:
    """Each row's last `n` real tokens. Rows are right padded, so each ends at its own column."""
    ends = (last_positions(attention_mask) + 1).tolist()
    return torch.stack([resid[j, end - n : end] for j, end in enumerate(ends)])


@torch.no_grad()
def post_instruction_mean(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, instructions: list[str], batch_size: int
) -> Candidates:
    """fp64 mean over prompts of the residual stream entering every layer, at each post-instruction position."""
    n_pos = post_instruction_length(tokenizer)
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
        out.append(logits[torch.arange(len(logits)), last_positions(batch.attention_mask)].float().cpu())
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
    finite = all(map(math.isfinite, score.values()))
    induces = score["induce"] > 0
    small_change = score["kl"] < max_kl
    return finite and induces and small_change


def select(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    diffs: Candidates,
    val: Split,
    refusal_tokens: list[str],
    max_kl: float,
    batch_size: int,
) -> dict:
    """Every candidate's scores (`grid`) and the chosen one (`choice`). Positions count from the end."""
    refusal_ids = token_ids(tokenizer, refusal_tokens)
    harmless_logits = last_token_logits(model, tokenizer, val.harmless, batch_size)
    n_pos, n_layers = diffs.shape[:2]
    grid = []
    for p in range(n_pos):
        for layer in range(int(MAX_LAYER_FRACTION * n_layers)):
            vector = diffs[p, layer].to(model.device, model.dtype)
            if vector.norm() < 1e-6:  # layer 0 at a template token: every prompt has the same input
                continue
            with removed(model, vector):
                bypass = refusal_score(last_token_logits(model, tokenizer, val.harmful, batch_size), refusal_ids)
                change = kl(harmless_logits, last_token_logits(model, tokenizer, val.harmless, batch_size))
            with added(model, layer, vector):
                induce = refusal_score(last_token_logits(model, tokenizer, val.harmless, batch_size), refusal_ids)
            grid.append({"position": p - n_pos, "layer": layer, "bypass": bypass, "induce": induce, "kl": change})
        print(f"[select] position {p - n_pos} scored", flush=True)
    kept = [g for g in grid if passes_filters(g, max_kl)]
    assert kept, f"no candidate has induce > 0 and kl < {max_kl}; Arditi et al. stop here too"
    return {"grid": grid, "choice": min(kept, key=lambda g: g["bypass"])}
