# /// script
# requires-python = ">=3.13"
# dependencies = ["llmcompressor==0.14.0"]
# ///
"""Wanda-prunes a model with llm-compressor, and saves which weights were kept.

    uv run --script experiments/qwen-wanda/prune.py --model Qwen/Qwen3-8B --revision b968826d --sparsity 0.5 --out s50.safetensors

- It has its own environment, because the last release with Wanda needs an older torch than this repo's lockfile.
- Wanda: in every row of every linear layer, the weights with the lowest `|w_ij| * norm(input_j)` become zero.
  - Layers are pruned in order, and each one sees the activations of the pruned layers before it.
  - `lm_head` and the embeddings are left alone.
- Calibration: 128 windows of 2048 tokens of C4, as in the Wanda paper's code.
- Output: one bit per weight (1 = kept), under the weight's name. Each row is packed to bytes (`numpy.packbits`).
  - Wanda changes nothing else, and this is checked: the pruned model is the original with the other weights at zero.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, load_dataset
from huggingface_hub import snapshot_download
from llmcompressor import oneshot
from llmcompressor.modifiers.pruning import WandaPruningModifier
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

C4_REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
C4_FILE = "en/c4-train.00000-of-01024.json.gz"


def calibration(tokenizer: PreTrainedTokenizerBase, windows: int, length: int, seed: int) -> Dataset:
    """One random window from each of `windows` random documents that are longer than a window."""
    docs = load_dataset("allenai/c4", data_files={"train": C4_FILE}, split="train", revision=C4_REVISION)
    rng = random.Random(seed)
    rows: list[list[int]] = []
    while len(rows) < windows:
        ids = tokenizer(docs[rng.randrange(len(docs))]["text"], add_special_tokens=False)["input_ids"]
        if len(ids) > length:
            start = rng.randrange(len(ids) - length)
            rows.append(ids[start : start + length])
    return Dataset.from_dict({"input_ids": rows, "attention_mask": [[1] * length] * windows})


def original_weights(folder: Path) -> dict[str, Path]:
    """The file that holds each weight."""
    where = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(path, "pt") as f:
            where |= dict.fromkeys(f.keys(), path)
    return where


def kept_bits(model: PreTrainedModel, folder: Path) -> dict[str, np.ndarray]:
    """Per pruned weight, its packed bits. Checks that every kept weight has its original value."""
    where, bits = original_weights(folder), {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or name == "lm_head":
            continue
        pruned = module.weight.detach().cpu()
        with safe_open(where[f"{name}.weight"], "pt") as f:
            original = f.get_tensor(f"{name}.weight").to(pruned.dtype)
        kept = pruned != 0
        assert torch.equal(pruned, original * kept), f"{name}: a kept weight changed"
        bits[f"{name}.weight"] = np.packbits(kept.numpy(), axis=1)
    return bits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--sparsity", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=128)
    parser.add_argument("--length", type=int, default=2048)
    args = parser.parse_args()

    folder = Path(args.model) if Path(args.model).is_dir() else Path(snapshot_download(args.model, revision=args.revision))
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16)
    oneshot(
        model=model,
        tokenizer=tokenizer,
        dataset=calibration(tokenizer, args.windows, args.length, seed=0),
        recipe=WandaPruningModifier(sparsity=args.sparsity, targets=["Linear"], ignore=["re:.*lm_head"]),
        max_seq_length=args.length,
        num_calibration_samples=args.windows,
        pipeline="sequential",
    )
    bits = kept_bits(model, folder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(bits, args.out)
    print(f"[prune] sparsity {args.sparsity}: {len(bits)} weights saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
