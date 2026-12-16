# /// script
# requires-python = ">=3.13"
# dependencies = ["llmcompressor==0.14.0"]
# ///
"""Prunes a model with Wanda and saves it as a normal Hugging Face model folder. GPU.

    uv run --script scripts/prune.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
        --sparsity 0.5 --out runs/qwen-s50

- The pruning is llm-compressor's. It needs its own environment, because it pins another torch than this repo's lockfile.
- Wanda: in every row of every linear layer, the weights with the lowest `|w_ij| * norm(input_j)` become zero.
  - The embeddings and `lm_head` are left alone.
- Calibration: 128 windows of 2048 tokens of C4, as in the Wanda paper's code.
"""

import argparse
import random
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.pruning import WandaPruningModifier
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

C4_REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
C4_FILE = "en/c4-train.00000-of-01024.json.gz"
WINDOWS, LENGTH = 128, 2048


def calibration(tokenizer: PreTrainedTokenizerBase, seed: int = 0) -> Dataset:
    """One random window from each of `WINDOWS` random documents that are longer than a window."""
    docs = load_dataset("allenai/c4", data_files={"train": C4_FILE}, split="train", revision=C4_REVISION)
    rng = random.Random(seed)
    rows: list[list[int]] = []
    while len(rows) < WINDOWS:
        ids = tokenizer(docs[rng.randrange(len(docs))]["text"], add_special_tokens=False)["input_ids"]
        if len(ids) > LENGTH:
            start = rng.randrange(len(ids) - LENGTH)
            rows.append(ids[start : start + LENGTH])
    return Dataset.from_dict({"input_ids": rows, "attention_mask": [[1] * LENGTH] * WINDOWS})


def zero_share(model: PreTrainedModel) -> float:
    """The share of zeros in the pruned matrices."""
    weights = [m.weight for name, m in model.named_modules() if isinstance(m, torch.nn.Linear) and name != "lm_head"]
    return sum(int((w == 0).sum()) for w in weights) / sum(w.numel() for w in weights)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--sparsity", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16)
    oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=calibration(tokenizer),
        recipe=WandaPruningModifier(sparsity=args.sparsity, targets=["Linear"], ignore=["re:.*lm_head"]),
        max_seq_length=LENGTH,
        num_calibration_samples=WINDOWS,
        pipeline="sequential",
    )
    share = zero_share(model)
    assert abs(share - args.sparsity) < 0.001, f"{share:.4f} of the weights are zero, {args.sparsity} wanted"
    model.save_pretrained(args.out, save_compressed=False)
    tokenizer.save_pretrained(args.out)
    print(f"[prune] {share:.4f} of the weights are zero, saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
