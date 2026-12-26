"""A Hugging Face chat LLM: loading, its chat prompt, reads of the residual stream, and greedy replies.

- Every model here is pre-norm: `h = h + attn(norm(h)); h = h + mlp(norm(h))`.
- Two module layouts:
  - Llama style (Qwen3, Llama 3): `layers`, `post_attention_layernorm`, `self_attn.o_proj`, `mlp.down_proj`;
  - GPT-2: `h`, `ln_2`, `attn.c_proj`, `mlp.c_proj`.
  - The two projections of each write the layer's output into the residual stream.
"""

import os
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from .batching import batches

SENTINEL = "⁣SENTINEL⁣"
"""Stands in for the instruction while the chat template is split around it."""


class Model(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    revision: str
    dtype: Literal["bfloat16", "float32"] = "bfloat16"


def load_tokenizer(model: Model) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model.name, revision=model.revision, token=os.environ.get("HF_TOKEN"))
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load(model: Model, device: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """In `model.dtype`, in eval mode."""
    llm = AutoModelForCausalLM.from_pretrained(
        model.name,
        revision=model.revision,
        dtype=getattr(torch, model.dtype),
        device_map=device,
        token=os.environ.get("HF_TOKEN"),
    )
    if device == "cpu":
        realign(llm)
    return llm.eval(), load_tokenizer(model)


@torch.no_grad()
def realign(model: PreTrainedModel) -> None:
    """Copies every weight into fresh memory, because a CPU load can leave them misaligned.

    - safetensors memory-maps the checkpoint, so a weight can start at any byte of the file.
    - On a Mac CPU (torch 2.15), matmul with such a weight is wrong.
      - Example: GPT-2 medium's `mlp.c_proj` of layer 0 started 2 bytes past a 64-byte boundary.
      - `x @ w` was off by 14.6 against the fp64 product. `x @ w.clone()` was off by 5e-5.
    """
    for param in model.parameters():
        param.data = param.data.clone()


def is_gpt2(model: PreTrainedModel) -> bool:
    return model.config.model_type == "gpt2"


def decoder_layers(model: PreTrainedModel) -> nn.ModuleList:
    decoder = model.get_decoder()
    return decoder.h if is_gpt2(model) else decoder.layers


def mlp_norm(model: PreTrainedModel, layer: int) -> nn.Module:
    """The norm the MLP of `layer` reads the residual stream through. Its input is resid_mid."""
    block = decoder_layers(model)[layer]
    return block.ln_2 if is_gpt2(model) else block.post_attention_layernorm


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
