"""A Hugging Face chat LLM: loading, its chat prompt, reads of the residual stream, and greedy replies.

- Every model here is pre-norm with Llama-style module names (Qwen3, Llama 3):
  - layer: `h = h + self_attn(norm(h)); h = h + mlp(norm(h))`;
  - `self_attn.o_proj` and `mlp.down_proj` write the layer's output into the residual stream.
"""

import os
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from .batching import batches
from .masks import Masks, prune

SENTINEL = "⁣SENTINEL⁣"
"""Stands in for the instruction while the chat template is split around it."""


class Model(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    revision: str
    masks: Path | None = None
    """The mask file of a pruned version of the model (`masks.py`). None: the original weights."""


def load_tokenizer(model: Model) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model.name, revision=model.revision, token=os.environ.get("HF_TOKEN"))
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load(model: Model, device: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """bf16, in eval mode, and pruned if the model has masks."""
    llm = AutoModelForCausalLM.from_pretrained(
        model.name, revision=model.revision, dtype=torch.bfloat16, device_map=device, token=os.environ.get("HF_TOKEN")
    )
    if model.masks is not None:
        prune(llm, Masks(model.masks))
    return llm.eval(), load_tokenizer(model)


def decoder_layers(model: PreTrainedModel) -> nn.ModuleList:
    return model.get_decoder().layers


def chat_prompt(tokenizer: PreTrainedTokenizerBase, instruction: str) -> str:
    """The model's chat template with the assistant turn opened. Qwen3's thinking is off.

    Prompts are tokenized without special tokens, so a BOS the template leaves out is added here.
    """
    messages = [{"role": "user", "content": instruction}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    bos = tokenizer.bos_token
    return prompt if bos is None or prompt.startswith(bos) else bos + prompt


def prompt_ids(tokenizer: PreTrainedTokenizerBase, instruction: str) -> list[int]:
    return tokenizer(chat_prompt(tokenizer, instruction), add_special_tokens=False)["input_ids"]


def prompt_rows(tokenizer: PreTrainedTokenizerBase, instructions: list[str]) -> list[list[int]]:
    return [prompt_ids(tokenizer, text) for text in instructions]


def post_instruction_tokens(tokenizer: PreTrainedTokenizerBase) -> list[str]:
    """The tokens the template puts after the instruction, as text. Token -1 of every prompt is the last of them.

    For Qwen3 with thinking off the suffix is `<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`, 9 tokens.
    Thinking off closes an empty think block in the prompt; with thinking on the model would write `<think>` itself.
    """
    suffix = chat_prompt(tokenizer, SENTINEL).split(SENTINEL, 1)[1]
    return [tokenizer.decode([i]) for i in tokenizer(suffix, add_special_tokens=False)["input_ids"]]


class StopForward(Exception):
    pass


@torch.no_grad()
def resid_pre(model: PreTrainedModel, layer: int, batch) -> Tensor:
    """[batch, seq, d_model]: the residual stream entering `layer`. Later layers are not run."""
    seen = {}

    def store_and_stop(_module, args, kwargs):
        seen["x"] = args[0] if args else kwargs["hidden_states"]
        raise StopForward

    handle = decoder_layers(model)[layer].register_forward_pre_hook(store_and_stop, with_kwargs=True)
    try:
        model.get_decoder()(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
    except StopForward:
        pass
    finally:
        handle.remove()
    return seen["x"]


@torch.no_grad()
def generate(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, instructions: list[str], max_new_tokens: int, batch_size: int
) -> list[str]:
    """Greedy replies, in the order of `instructions`."""
    rows = prompt_rows(tokenizer, instructions)
    replies = []
    for batch in batches(rows, tokenizer.pad_token_id, batch_size, model.device, side="left"):
        out = model.generate(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        replies += tokenizer.batch_decode(out[:, batch.input_ids.shape[1] :], skip_special_tokens=True)
    return replies
