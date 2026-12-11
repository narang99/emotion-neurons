"""Response-only supervised loss for chat targets."""

import torch

from refabl import chat

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def tokenize_targets(tokenizer, contexts: list[list[dict]], responses: list[str], device) -> dict:
    """Right-padded input_ids/attention_mask/labels. Only the response tokens get a loss."""
    ids, labels = [], []
    for messages, response in zip(contexts, responses):
        prompt, target = chat.training_text(tokenizer, messages, response)
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        target_ids = tokenizer(target, add_special_tokens=False).input_ids
        ids.append(prompt_ids + target_ids)
        labels.append([-100] * len(prompt_ids) + target_ids)
    width = max(map(len, ids))
    pad = tokenizer.pad_token_id
    return {
        "input_ids": torch.tensor([x + [pad] * (width - len(x)) for x in ids], device=device),
        "attention_mask": torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids], device=device),
        "labels": torch.tensor([y + [-100] * (width - len(y)) for y in labels], device=device),
    }


def cross_entropy(model, batch: dict) -> torch.Tensor:
    return model(**batch).loss
