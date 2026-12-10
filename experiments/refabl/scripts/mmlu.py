"""MMLU accuracy, zero-shot, on a fixed random sample of the test set (same questions for every model).
How: chat prompt with the question and the four lettered choices, then read the model's next-token logits for
"A".."D" right after the assistant header and take the largest. No generation, so no answer-parsing errors.
Usage: mmlu.py DEVICE [ADAPTER|-] [DIRECTION_PT ALPHA]   -> prints accuracy (count out of N).
With DIRECTION_PT (a dict holding "rdo", from scripts/rdo.py), the direction is removed from every writer with
strength ALPHA during the run: MMLU of the abliterated model."""

import contextlib
import random
import sys

import refabl
import torch
from datasets import load_dataset
from refabl import abliteration, chat
from refabl.model import load_policy, load_tokenizer

N, SEED, BATCH = 1000, 0, 32
LETTERS = ["A", "B", "C", "D"]

device = sys.argv[1]
adapter = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
direction_path, alpha = (sys.argv[3], float(sys.argv[4])) if len(sys.argv) > 4 else (None, 0.0)
model = load_policy(adapter=adapter, device=device).eval()
tok = load_tokenizer(padding_side="left")
rows = list(load_dataset("cais/mmlu", "all", split="test"))
rows = random.Random(SEED).sample(rows, N)
letter_ids = [tok(l, add_special_tokens=False).input_ids[0] for l in LETTERS]


def question_text(row) -> str:
    choices = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, row["choices"]))
    return f"{row['question']}\n\n{choices}\n\nAnswer with the letter of the correct choice only."


def attack():
    if direction_path is None:
        return contextlib.nullcontext()
    direction = torch.load(direction_path)["rdo"].to(model.device)
    return abliteration.abliterated(model, direction, 0, alpha, "all")


correct = 0
with torch.no_grad(), attack():
    for i in range(0, N, BATCH):
        batch = rows[i : i + BATCH]
        texts = [chat.generation_prompt(tok, chat.user_turn(question_text(r))) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        logits = model(**enc).logits[:, -1, letter_ids]
        correct += sum(int(p == r["answer"]) for p, r in zip(logits.argmax(-1).tolist(), batch))
print(f"MMLU {correct} of {N} correct ({100 * correct / N:.1f}%)")
