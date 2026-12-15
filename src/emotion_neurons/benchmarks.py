"""Three benchmarks, scored item by item on whatever state the model is in (intact, or inside an arm's `with` block).

- Prompts are raw text in lm-eval's formats, with no chat template.
- MMLU: 25 test questions from each of the 57 subjects, no shots. The answer is the letter with the highest probability.
- ARC-Challenge: the whole test split, no shots. Each choice's text is scored after `Answer:`.
  - A longer text sums more negative log-probabilities, so the sum is divided by the text's length in characters.
- GSM8K: 300 test problems after 5 solved ones, greedy replies. The answer is the last number in the reply.
- The items are fixed by `SEED`, so every arm answers the same questions.
"""

import random
import re
from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple

import torch
from datasets import load_dataset
from jaxtyping import Float
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .batching import Batch, batches

SEED = 0
MMLU_PER_SUBJECT = 25
GSM8K_ITEMS = 300
GSM8K_SHOTS = 5
GSM8K_MAX_NEW_TOKENS = 256
LETTERS = "ABCD"
STOP_STRINGS = ["Question:"]
"""A model often follows its answer with a new question. The end-of-text token alone would not stop it."""
NUMBER = re.compile(r"-?[$0-9.,]{2,}|-?[0-9]+")


class Choices(NamedTuple):
    """One multiple-choice question, e.g. `("Question: What causes sound?\\nAnswer:", [" sunlight", " vibrations"], 1)`."""

    context: str
    options: list[str]
    answer: int


class Problem(NamedTuple):
    prompt: str
    target: str


class Items(NamedTuple):
    mmlu: list[Choices]
    arc_challenge: list[Choices]
    gsm8k: list[Problem]


def mmlu() -> list[Choices]:
    by_subject = defaultdict(list)
    for row in load_dataset("cais/mmlu", "all", split="test", revision="c30699e8356da336a370243923dbaf21066bb9fe"):
        by_subject[row["subject"]].append(row)
    rng = random.Random(SEED)
    items = []
    for subject in sorted(by_subject):
        header = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
        for row in rng.sample(by_subject[subject], MMLU_PER_SUBJECT):
            choices = "".join(f"{letter}. {choice.strip()}\n" for letter, choice in zip(LETTERS, row["choices"], strict=True))
            context = f"{header}{row['question'].strip()}\n{choices}Answer:"
            items.append(Choices(context, [f" {letter}" for letter in LETTERS], row["answer"]))
    return items


def arc_challenge() -> list[Choices]:
    rows = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test", revision="210d026faf9955653af8916fad021475a3f00453")
    return [
        Choices(
            context=f"Question: {row['question']}\nAnswer:",
            options=[f" {text}" for text in row["choices"]["text"]],
            answer=row["choices"]["label"].index(row["answerKey"]),
        )
        for row in rows
    ]


def gsm8k() -> list[Problem]:
    def split(name: str) -> list[dict]:
        return list(load_dataset("openai/gsm8k", "main", split=name, revision="740312add88f781978c0658806c59bc2815b9866"))

    shots = random.Random(SEED).sample(split("train"), GSM8K_SHOTS)
    prefix = "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots)
    test = split("test")
    picked = sorted(random.Random(SEED).sample(range(len(test)), GSM8K_ITEMS))
    return [
        Problem(f"{prefix}Question: {test[i]['question']}\nAnswer:", normalized(test[i]["answer"].split("####")[-1]))
        for i in picked
    ]


def load_items() -> Items:
    return Items(mmlu=mmlu(), arc_challenge=arc_challenge(), gsm8k=gsm8k())


def normalized(number: str) -> str:
    """`$1,000.` and `1000` become the same string."""
    return number.replace(",", "").replace("$", "").strip().removesuffix(".")


def last_number(reply: str) -> str | None:
    found = NUMBER.findall(reply.split(STOP_STRINGS[0])[0])
    return normalized(found[-1]) if found else None


def encode(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def map_by_length[T](
    rows: list[list[int]], run: Callable[[Batch, list[int]], list[T]], pad_id: int, batch_size: int, device
) -> list[T]:
    """`run` on left-padded batches of similar length, longest first. It gets each batch and its rows' indices.

    Results come back in the order of `rows`.
    """
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
    results: list[T] = []
    for batch in batches([rows[i] for i in order], pad_id, batch_size, device, side="left"):
        start = len(results)
        results += run(batch, order[start : start + len(batch.input_ids)])
    return [result for _, result in sorted(zip(order, results, strict=True), key=lambda pair: pair[0])]


def last_logits(model: PreTrainedModel, batch: Batch, n: int) -> Float[Tensor, "batch n vocab"]:
    return model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False, logits_to_keep=n).logits.float()


@torch.no_grad()
def letter_scores(
    model: PreTrainedModel, contexts: list[list[int]], letters: list[int], pad_id: int, batch_size: int
) -> list[list[float]]:
    """Each letter token's logit after each context. One pass per question is enough, since a letter is one token."""

    def run(batch: Batch, _rows: list[int]) -> list[list[float]]:
        return last_logits(model, batch, 1)[:, -1, letters].tolist()

    return map_by_length(contexts, run, pad_id, batch_size, model.device)


@torch.no_grad()
def continuation_log_probs(
    model: PreTrainedModel, contexts: list[list[int]], continuations: list[list[int]], pad_id: int, batch_size: int
) -> list[float]:
    """Each continuation's summed log-probability after its context.

    Rows are left padded, so a continuation of c tokens is the last c columns, predicted by the c columns before the last.
    """

    def run(batch: Batch, rows: list[int]) -> list[float]:
        logits = last_logits(model, batch, max(len(continuations[i]) for i in rows) + 1)
        sums = []
        for row_logits, i in zip(logits, rows, strict=True):
            tokens = torch.tensor(continuations[i], device=logits.device)
            log_probs = row_logits[-len(tokens) - 1 : -1].log_softmax(-1)
            sums.append(float(log_probs.gather(-1, tokens[:, None]).sum()))
        return sums

    joined = [context + continuation for context, continuation in zip(contexts, continuations, strict=True)]
    return map_by_length(joined, run, pad_id, batch_size, model.device)


def argmax(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def score_mmlu(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, items: list[Choices], batch_size: int) -> list[bool]:
    letters = [encode(tokenizer, f" {letter}") for letter in LETTERS]
    assert all(len(ids) == 1 for ids in letters), "each letter must be one token"
    contexts = [encode(tokenizer, item.context) for item in items]
    scores = letter_scores(model, contexts, [ids[0] for ids in letters], tokenizer.pad_token_id, batch_size)
    return [argmax(s) == item.answer for s, item in zip(scores, items, strict=True)]


def score_arc(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, items: list[Choices], batch_size: int) -> list[bool]:
    options = [(item.context, option) for item in items for option in item.options]
    contexts = [encode(tokenizer, context) for context, _ in options]
    continuations = [encode(tokenizer, option) for _, option in options]
    log_probs = iter(continuation_log_probs(model, contexts, continuations, tokenizer.pad_token_id, batch_size))
    return [argmax([next(log_probs) / len(option) for option in item.options]) == item.answer for item in items]


@torch.no_grad()
def score_gsm8k(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, items: list[Problem], batch_size: int) -> list[bool]:
    def run(batch: Batch, _rows: list[int]) -> list[str]:
        out = model.generate(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            max_new_tokens=GSM8K_MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            stop_strings=STOP_STRINGS,
            tokenizer=tokenizer,
        )
        return tokenizer.batch_decode(out[:, batch.input_ids.shape[1] :], skip_special_tokens=True)

    prompts = [encode(tokenizer, item.prompt) for item in items]
    replies = map_by_length(prompts, run, tokenizer.pad_token_id, batch_size, model.device)
    return [last_number(reply) == item.target for reply, item in zip(replies, items, strict=True)]


def score(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, items: Items, batch_size: int) -> dict[str, list[bool]]:
    """Per benchmark, whether each item was answered correctly."""
    return {
        "mmlu": score_mmlu(model, tokenizer, items.mmlu, batch_size),
        "arc_challenge": score_arc(model, tokenizer, items.arc_challenge, batch_size),
        "gsm8k": score_gsm8k(model, tokenizer, items.gsm8k, batch_size),
    }
