"""Logits of Qwen-7B-Chat from its own 2023 model code, for test_qwen1_load.py. GPU, 16 GB in bf16, 31 GB in fp32.

It needs an old transformers, so it runs in its own environment (pyproject.toml next to this script):

    uv run --project tests/integration/qwen1 python tests/integration/qwen1/original.py runs/qwen1_load [--dtype float32]

- Inputs come from inputs.json:
  - each instruction in Qwen-1's chat format, made by Qwen-1's own `make_context` (qwen_generation_utils);
  - one long plain text, to check positions far from the start (it must stay under `seq_length`, 2048).
- Each input runs alone, so there is no padding to treat differently on the two sides.
- Saves <out>/original.safetensors, per input i:
  - `ids.i`: the token ids. The converted side runs on these same ids;
  - `positions.i`: the positions kept. Every position of a short input, every 16th of a long one, and the last;
  - `logits.i`: logits at those positions, over the full vocabulary, saved as fp32.
  - metadata `dtype`: the dtype the model ran in.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

INPUTS = json.loads((Path(__file__).parent / "inputs.json").read_text())
SYSTEM = "You are a helpful assistant."
STRIDE, SHORT = 16, 128


def kept_positions(n: int) -> list[int]:
    """All positions of a short input. Of a long one, every 16th and the last: full-vocab logits are 0.6 MB each."""
    return list(range(n)) if n <= SHORT else sorted(set(range(0, n, STRIDE)) | {n - 1})


def chat_ids(tokenizer, instruction: str) -> list[int]:
    make_context = get_class_from_dynamic_module(
        "qwen_generation_utils.make_context", INPUTS["repo"], revision=INPUTS["revision"]
    )
    _, tokens = make_context(tokenizer, instruction, system=SYSTEM, chat_format="chatml")
    return tokens


def all_ids(tokenizer) -> list[list[int]]:
    long = INPUTS["long_text"]
    return [chat_ids(tokenizer, text) for text in INPUTS["instructions"]] + [
        tokenizer(long["paragraph"] * long["repeats"]).input_ids
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    return parser.parse_args()


def main():
    args = parse_args()
    out, dtype = args.out, getattr(torch, args.dtype)
    repo, revision = INPUTS["repo"], INPUTS["revision"]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=revision,
        trust_remote_code=True,
        torch_dtype=dtype,
        fp32=dtype == torch.float32,
        bf16=dtype == torch.bfloat16,
        fp16=False,
        use_flash_attn=False,
        device_map="cuda",
    ).eval()
    tensors = {}
    for i, ids in enumerate(all_ids(tokenizer)):
        assert len(ids) < model.config.seq_length, f"input {i}: {len(ids)} tokens, beyond seq_length"
        positions = kept_positions(len(ids))
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0]
        tensors |= {
            f"ids.{i}": torch.tensor(ids),
            f"positions.{i}": torch.tensor(positions),
            f"logits.{i}": logits[positions].float().cpu().contiguous(),
        }
        print(f"[input {i}] {len(ids)} tokens, {len(positions)} positions kept", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "original.safetensors"), metadata={"dtype": args.dtype})
    print(f"[saved] {out / 'original.safetensors'}")


if __name__ == "__main__":
    main()
