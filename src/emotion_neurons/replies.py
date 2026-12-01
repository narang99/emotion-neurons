"""Prompts with replies, as token ids, so a band fit can count its KL at the reply tokens only.

- Why: a generation task is scored on the model's own reply. Bands fitted on general text, or on human-written
  answers, never saw the model's own reasoning tokens (`goodfire-learned-benchmarks`, issue #71).
- GSM8K: train questions in the scored prompt (`benchmarks.gsm8k`), the same shots as the scored run.
  - The shots are drawn with the scored run's seed and left out of the questions, so no question repeats a shot.
  - `model`: the intact model's greedy reply, generated and cut as the benchmark does.
  - `gold`: the worked solution of the dataset, as the shots show it. The control for "own text or human text".
- Refusal (`instructions`): the refusal paper's train instructions in the chat template, the intact model's reply.
  - The val split stays out: the refusal check of `refusal_ablation.py` reads it.
  - `refused`: whether the reply holds a refusal phrase (`directions.is_refusal`).
- Chat: the first user turn of UltraChat `test_sft` (the general text reads `train_sft`), the intact model's reply.
  - Rows from `skip` on, passing over prompts longer than `max_prompt_tokens`, until `n_items` are kept.
- Chat replies stop at `<|im_end|>` or the end-of-text token. The end token is not kept in the reply.
- Prompt and reply are encoded apart, as generation splits them. Trailing white space of a reply is dropped.
- Read positions: position p predicts token p + 1, so the positions from the last prompt token to the second-to-last
  reply token. With 3 prompt tokens and 2 reply tokens:

      tokens     P0 P1 P2 R0 R1
      read        .  .  x  x  .
"""

import random
from collections.abc import Iterator
from pathlib import Path

import torch
from jaxtyping import Int
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .ablation import MeanAblation, ReadBatch, next_token_log_probs, prompt_batches
from .batching import batches, longest_first, map_rows
from .benchmarks.gsm8k import few_shot_prefix, flexible_answer, greedy_replies, target
from .benchmarks.multiple_choice import encode, subsample
from .config import ChatReplies, Gsm8kReplies, InstructionReplies, ReplyTask
from .datasets import example_set
from .directions import is_refusal
from .models import ModelAdapter


class Reply(BaseModel):
    prompt_ids: list[int]
    reply_ids: list[int]
    reply: str
    correct: bool | None = None
    """GSM8K: whether the reply's last number is the target (lm-eval's `flexible`)."""
    category: str | None = None
    """Refusal: `harmful` or `harmless`."""
    refused: bool | None = None
    """Refusal: whether the reply holds a refusal phrase."""


class ReplySet(BaseModel):
    task: ReplyTask
    items: list[Reply]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json())

    @classmethod
    def load(cls, path: Path) -> "ReplySet":
        return cls.model_validate_json(path.read_text())


def reply_positions(prompt_len: int, reply_len: int) -> list[int]:
    return list(range(prompt_len - 1, prompt_len + reply_len - 1))


def reply_batches(replies: list[Reply], pad_id: int, batch_size: int, device: str | torch.device) -> Iterator[ReadBatch]:
    rows = [r.prompt_ids + r.reply_ids for r in replies]
    positions = [reply_positions(len(r.prompt_ids), len(r.reply_ids)) for r in replies]
    return prompt_batches(rows, positions, pad_id, batch_size, device)


def gsm8k_questions(cfg: Gsm8kReplies) -> tuple[str, list[dict]]:
    """(the shot prefix, the rows to answer), without the rows the prefix shows. The shots are always train rows."""
    from datasets import load_dataset

    train = list(load_dataset("openai/gsm8k", "main", split="train"))
    prefix = few_shot_prefix(train, cfg.shots, cfg.shot_seed)
    shots = {e["question"] for e in random.Random(cfg.shot_seed).sample(train, cfg.shots)}
    rows = train if cfg.split == "train" else list(load_dataset("openai/gsm8k", "main", split=cfg.split))
    rest = [row for row in rows if row["question"] not in shots]
    return prefix, subsample(rest, cfg.n_items, cfg.seed)


def gsm8k_replies(cfg: Gsm8kReplies, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ReplySet:
    prefix, rows = gsm8k_questions(cfg)
    prompts = [encode(tokenizer, f"{prefix}Question: {row['question']}\nAnswer:") for row in rows]
    if cfg.source == "model":
        texts = greedy_replies(model, tokenizer, prompts, cfg.max_new_tokens, cfg.batch_size)
    else:
        texts = [f" {row['answer']}" for row in rows]
    texts = [t.rstrip() for t in texts]
    items = [
        Reply(prompt_ids=p, reply_ids=encode(tokenizer, t), reply=t, correct=flexible_answer(t) == target(row["answer"]))
        for p, t, row in zip(prompts, texts, rows)
    ]
    return ReplySet(task=cfg, items=[i for i in items if i.reply_ids])


class PositionKL(BaseModel):
    """KL(intact || ablated) per bin of reply positions: bin i holds positions i * bin_size to (i + 1) * bin_size - 1."""

    bin_size: int
    mean_kl: list[float]
    positions: list[int]

    def overall(self) -> float:
        return sum(k * n for k, n in zip(self.mean_kl, self.positions)) / sum(self.positions)


def reply_index(prompt_lens: list[int], width: int) -> Int[Tensor, "batch seq"]:
    """Per position, the index in the reply of the token it predicts. Negative in the prompt. Rows are right padded."""
    return torch.arange(width)[None, :] - torch.tensor(prompt_lens)[:, None] + 1


@torch.no_grad()
def kl_by_reply_position(
    model: PreTrainedModel,
    adapter: ModelAdapter,
    ablation: MeanAblation,
    replies: list[Reply],
    pad_id: int,
    batch_size: int,
    bin_size: int,
) -> PositionKL:
    """Teacher-forced on `replies`: does the ablated model drift further from the intact one later in a reply?"""
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    rows = [r.prompt_ids + r.reply_ids for r in replies]
    for batch in batches(rows, pad_id, batch_size, model.device):
        items = [replies[i] for i in batch.index]
        index = reply_index([len(r.prompt_ids) for r in items], batch.input_ids.shape[1]).to(model.device)
        reply_lens = torch.tensor([len(r.reply_ids) for r in items], device=model.device)
        read = (index >= 0) & (index < reply_lens[:, None])
        read_batch = ReadBatch(batch.input_ids, batch.attention_mask, read)
        intact = next_token_log_probs(model, read_batch)
        with ablation.applied(model, adapter):
            ablated = next_token_log_probs(model, read_batch)
        kl = (intact.exp() * (intact - ablated)).sum(-1)
        for b, value in zip((index[read] // bin_size).tolist(), kl.tolist()):
            sums[b] = sums.get(b, 0.0) + value
            counts[b] = counts.get(b, 0) + 1
    bins = range(max(counts) + 1)
    return PositionKL(
        bin_size=bin_size,
        mean_kl=[sums.get(b, 0.0) / max(counts.get(b, 0), 1) for b in bins],
        positions=[counts.get(b, 0) for b in bins],
    )


def chat_end_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return sorted({t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id, im_end) if isinstance(t, int)})


@torch.no_grad()
def chat_greedy_replies(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, prompts: list[list[int]], max_new_tokens: int, batch_size: int
) -> list[str]:
    """Greedy replies in prompt order, cut at the first end token, special tokens dropped."""
    ends = chat_end_ids(tokenizer)

    def run(batch) -> list[str]:
        width = batch.input_ids.shape[1]
        out = model.generate(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=ends,
        )
        return [tokenizer.decode(row[width:].tolist(), skip_special_tokens=True) for row in out]

    batched = batches(prompts, tokenizer.pad_token_id, batch_size, model.device, side="left", order=longest_first(prompts))
    return map_rows(batched, run)


def instruction_replies(
    cfg: InstructionReplies, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, adapter: ModelAdapter
) -> ReplySet:
    examples = [e for e in example_set(cfg.data).examples() if e.split == cfg.split]
    prompts = [encode(tokenizer, adapter.chat_prompt(tokenizer, e.text)) for e in examples]
    texts = [t.rstrip() for t in chat_greedy_replies(model, tokenizer, prompts, cfg.max_new_tokens, cfg.batch_size)]
    items = [
        Reply(
            prompt_ids=p,
            reply_ids=encode(tokenizer, t),
            reply=t,
            category=e.category,
            refused=is_refusal(t, cfg.refusal.refusal_phrases),
        )
        for p, t, e in zip(prompts, texts, examples)
    ]
    return ReplySet(task=cfg, items=[i for i in items if i.reply_ids])


def chat_replies(cfg: ChatReplies, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, adapter: ModelAdapter) -> ReplySet:
    from datasets import load_dataset

    rows = load_dataset(cfg.path, split=cfg.split)
    prompts = []
    for row in rows.select(range(cfg.skip, len(rows))):
        prompt = encode(tokenizer, adapter.chat_prompt(tokenizer, row["prompt"]))
        if len(prompt) <= cfg.max_prompt_tokens:
            prompts.append(prompt)
        if len(prompts) == cfg.n_items:
            break
    texts = [t.rstrip() for t in chat_greedy_replies(model, tokenizer, prompts, cfg.max_new_tokens, cfg.batch_size)]
    items = [Reply(prompt_ids=p, reply_ids=encode(tokenizer, t), reply=t) for p, t in zip(prompts, texts)]
    return ReplySet(task=cfg, items=[i for i in items if i.reply_ids])


def task_replies(task: ReplyTask, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, adapter: ModelAdapter) -> ReplySet:
    match task:
        case Gsm8kReplies():
            return gsm8k_replies(task, model, tokenizer)
        case InstructionReplies():
            return instruction_replies(task, model, tokenizer, adapter)
        case ChatReplies():
            return chat_replies(task, model, tokenizer, adapter)
