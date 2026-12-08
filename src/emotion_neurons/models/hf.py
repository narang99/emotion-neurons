"""Native transformers models (Qwen3 and others): AutoModelForCausalLM and the tokenizer's own chat template."""

import os

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from ..config import HFModel


def hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


class HFAdapter:
    def __init__(self, cfg: HFModel):
        self.cfg = cfg

    def load(self, device: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        """bf16 and right padding, as every run here assumes."""
        model = AutoModelForCausalLM.from_pretrained(
            self.cfg.name, revision=self.cfg.revision, dtype=torch.bfloat16, device_map=device, token=hf_token()
        )
        return model.eval(), self.load_tokenizer()

    def load_tokenizer(self) -> PreTrainedTokenizerBase:
        tokenizer = AutoTokenizer.from_pretrained(self.cfg.name, revision=self.cfg.revision, token=hf_token())
        tokenizer.padding_side = "right"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def chat_prompt(self, tokenizer: PreTrainedTokenizerBase, instruction: str) -> str:
        """The model's own chat template, with the assistant turn opened; Qwen3's thinking turned off.

        Prompts are tokenized without special tokens, so a BOS the template leaves out is added here.
        """
        messages = [{"role": "user", "content": instruction}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        bos = tokenizer.bos_token
        return prompt if bos is None or prompt.startswith(bos) else bos + prompt

    def tensor_name(self, kind: str, layer: int | None = None) -> str:
        return {
            "down_proj": f"model.layers.{layer}.mlp.down_proj.weight",
            "lm_head": "lm_head.weight",
            "final_norm": "model.norm.weight",
        }[kind]

    def layers(self, model: PreTrainedModel) -> nn.ModuleList:
        """The decoder layers. Multimodal wrappers (Gemma 4) keep the text stack under `model.language_model`."""
        inner = model.model
        return inner.language_model.layers if hasattr(inner, "language_model") else inner.layers

    def n_layers(self, model: PreTrainedModel) -> int:
        return len(self.layers(model))

    def forward(self, model: PreTrainedModel, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return model(input_ids=input_ids, attention_mask=attention_mask)

    def mlp(self, model: PreTrainedModel, layer: int) -> nn.Module:
        return self.layers(model)[layer].mlp

    def attn(self, model: PreTrainedModel, layer: int) -> nn.Module:
        return self.layers(model)[layer].self_attn
