"""Benchmark text to fit band thresholds on: train-split items in the scored prompt format, with the correct answer.

- Why: thresholds fitted on general text give up activity that benchmarks need (`goodfire-learned-thresholds`).
  Adding benchmark-shaped text to the training text lets the fit see it.
- Never the scored items: every benchmark reads a split that the benchmarks do not score.
  - MMLU `auxiliary_train` (scored: `test`); ARC `train` (scored: `test`); HellaSwag `train` (scored: `validation`);
    WinoGrande xl `train` (scored: `validation`); GSM8K `train` (scored: `test`).
- One item is one text: the prompt exactly as `sources` builds it, then the correct continuation.
  - Multiple choice: the context of the correct option, then its continuation.
  - GSM8K: `Question: ...\\nAnswer: <worked solution with #### N>`, the format of its shots.
- Items are shuffled with a seed, joined with a blank line between them, and cut into windows, until a token budget
  per benchmark is reached.
  - Why joined: most items are one short sentence (WinoGrande, ARC), under the minimum window of general text.
    Cut one by one, those were dropped, so the fit saw too few of them, and only the longest.
  - The joined stream reads like a few-shot prompt. A window never mixes two benchmarks.
"""

import random

from datasets import load_dataset
from transformers import PreTrainedTokenizerBase

from ..config import BenchmarkText
from .multiple_choice import MCItem, Option
from .sources import LETTERS, hellaswag_clean, mmlu_header, mmlu_question


def with_answer(item: MCItem) -> str:
    """The text the model reads for the correct option, then that option's continuation."""
    correct = item.options[item.answer]
    return correct.context + correct.continuation


def mmlu_train() -> list[str]:
    """`auxiliary_train` rows have no subject, so the header is the generic one."""
    rows = load_dataset("cais/mmlu", "all", split="auxiliary_train")
    return [
        with_answer(
            MCItem(
                options=[
                    Option(mmlu_header(row["subject"] or "general knowledge") + mmlu_question(row), f" {letter}")
                    for letter in LETTERS
                ],
                answer=row["answer"],
            )
        )
        for row in rows
    ]


def arc_train(subset: str) -> list[str]:
    config = {"easy": "ARC-Easy", "challenge": "ARC-Challenge"}[subset]
    texts = []
    for row in load_dataset("allenai/ai2_arc", config, split="train"):
        if row["answerKey"] not in row["choices"]["label"]:
            continue  # a few rows use numeric keys for lettered labels; skip rather than guess
        answer = row["choices"]["text"][row["choices"]["label"].index(row["answerKey"])]
        texts.append(f"Question: {row['question']}\nAnswer: {answer}")
    return texts


def hellaswag_train() -> list[str]:
    texts = []
    for row in load_dataset("Rowan/hellaswag", split="train"):
        context = hellaswag_clean(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
        texts.append(f"{context} {hellaswag_clean(row['endings'][int(row['label'])])}")
    return texts


def winogrande_train() -> list[str]:
    texts = []
    for row in load_dataset("allenai/winogrande", "winogrande_xl", split="train"):
        blank = row["sentence"].index("_")
        texts.append(row["sentence"][:blank] + row[f"option{row['answer']}"] + " " + row["sentence"][blank + 1 :].strip())
    return texts


def gsm8k_train() -> list[str]:
    return [
        f"Question: {row['question']}\nAnswer: {row['answer']}" for row in load_dataset("openai/gsm8k", "main", split="train")
    ]


def texts_for(name: str) -> list[str]:
    match name:
        case "mmlu":
            return mmlu_train()
        case "arc_easy":
            return arc_train("easy")
        case "arc_challenge":
            return arc_train("challenge")
        case "hellaswag":
            return hellaswag_train()
        case "winogrande":
            return winogrande_train()
        case "gsm8k":
            return gsm8k_train()
    raise ValueError(f"no train text for {name}")


SEPARATOR = "\n\n"


def cut(ids: list[int], window: int, min_window: int) -> list[list[int]]:
    """Windows of at most `window` tokens, as general text is cut (`texts.corpus_windows`)."""
    return [ids[s : s + window] for s in range(0, len(ids), window) if len(ids[s : s + window]) >= min_window]


def joined_ids(texts: list[str], tokenizer: PreTrainedTokenizerBase, budget: int) -> list[int]:
    """The token ids of `texts` joined by `SEPARATOR`, taking whole texts until `budget` tokens."""
    separator = tokenizer(SEPARATOR, add_special_tokens=False)["input_ids"]
    ids: list[int] = []
    for text in texts:
        if len(ids) >= budget:
            break
        ids += (separator if ids else []) + tokenizer(text, add_special_tokens=False)["input_ids"]
    return ids


def benchmark_windows(cfg: BenchmarkText, tokenizer: PreTrainedTokenizerBase, window: int, min_window: int) -> list[list[int]]:
    windows = []
    for name, budget in cfg.tokens.items():
        texts = texts_for(name)
        random.Random(cfg.seed).shuffle(texts)
        ours = cut(joined_ids(texts, tokenizer, budget), window, min_window)
        windows += ours
        print(f"[benchmark text] {name}: {len(ours)} windows, {sum(len(w) for w in ours)} tokens", flush=True)
    return windows
