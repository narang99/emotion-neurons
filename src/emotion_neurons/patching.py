"""Activation patching: which blocks carry refusal? After Zhang & Nanda 2024, as used in arXiv 2603.25035.

- Every harmful prompt is paired with a harmless one. A block is one layer's attention or MLP.
- One block's output in the one run is replaced by its output in the other run, and the refusal score is read again.
  - `removes`: harmless outputs go into the harmful run. Does refusal go away?
  - `brings`: harmful outputs go into the harmless run. Does refusal appear?
- Two prompts differ in length. So the patch covers only the tokens that every prompt shares: the chat template after the
  instruction.
- Recovery: the share of the score gap between the two runs that the patch closes. 0 is no effect, 1 is the whole gap.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from jaxtyping import Float
from torch import Tensor, nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import Batch, at_from_end, batches, last_positions
from .data import Split
from .direction import refusal_score
from .model import decoder_layers, post_instruction_tokens, prompt_rows

Outputs = Float[Tensor, "batch n d_model"]


def blocks(model: PreTrainedModel) -> dict[str, nn.Module]:
    """Per block, the matrix that writes its output into the residual stream. Example name: `mlp 21`."""
    found = {}
    for i, layer in enumerate(decoder_layers(model)):
        found |= {f"attn {i}": layer.self_attn.o_proj, f"mlp {i}": layer.mlp.down_proj}
    return found


def last_n(batch: Batch, n: int) -> tuple[Tensor, Tensor]:
    """Indexes of each row's last `n` real tokens, for `x[rows, columns]`."""
    device = batch.input_ids.device
    columns = last_positions(batch.attention_mask)[:, None] + torch.arange(1 - n, 1, device=device)
    return torch.arange(len(columns), device=device)[:, None], columns


def final_logits(model: PreTrainedModel, batch: Batch) -> Float[Tensor, "batch vocab"]:
    logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits
    return at_from_end(logits, batch.attention_mask, -1).float().cpu()


def run_and_store(model: PreTrainedModel, batch: Batch, n: int) -> tuple[Tensor, dict[str, Outputs]]:
    """The last logits, and every block's output at the last `n` tokens."""
    stored, where = {}, last_n(batch, n)

    def store(name: str):
        def hook(_module, _args, output: Tensor) -> None:
            stored[name] = output[where].clone()

        return hook

    handles = [module.register_forward_hook(store(name)) for name, module in blocks(model).items()]
    try:
        return final_logits(model, batch), stored
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def patched(module: nn.Module, batch: Batch, outputs: Outputs) -> Iterator[None]:
    """`module` writes `outputs` at the last tokens of `batch`."""
    where = last_n(batch, outputs.shape[1])

    def replace(_module, _args, output: Tensor) -> Tensor:
        output = output.clone()
        output[where] = outputs
        return output

    handle = module.register_forward_hook(replace)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def patch_blocks(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, pairs: Split, refusal_ids: list[int], batch_size: int
) -> dict:
    """The refusal score of both runs, and each block's two recoveries. Pair i is harmful prompt i and harmless prompt i."""
    n = len(post_instruction_tokens(tokenizer))
    sides = [
        batches(prompt_rows(tokenizer, p), tokenizer.pad_token_id, batch_size, model.device)
        for p in (pairs.harmful, pairs.harmless)
    ]
    logits: dict[str, list[Tensor]] = {}

    def keep(name: str, values: Tensor) -> None:
        logits.setdefault(name, []).append(values)

    for harmful, harmless in zip(*sides, strict=True):
        harmful_logits, harmful_outputs = run_and_store(model, harmful, n)
        harmless_logits, harmless_outputs = run_and_store(model, harmless, n)
        keep("harmful", harmful_logits)
        keep("harmless", harmless_logits)
        for name, module in blocks(model).items():
            with patched(module, harmful, harmless_outputs[name]):
                keep(f"removes {name}", final_logits(model, harmful))
            with patched(module, harmless, harmful_outputs[name]):
                keep(f"brings {name}", final_logits(model, harmless))
    score = {name: refusal_score(torch.cat(values), refusal_ids) for name, values in logits.items()}
    gap = score["harmful"] - score["harmless"]
    recovery = {
        name: {
            "removes": (score["harmful"] - score[f"removes {name}"]) / gap,
            "brings": (score[f"brings {name}"] - score["harmless"]) / gap,
        }
        for name in blocks(model)
    }
    return {"harmful": score["harmful"], "harmless": score["harmless"], "recovery": recovery}
