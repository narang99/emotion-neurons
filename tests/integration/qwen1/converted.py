"""Logits of Qwen-7B-Chat converted to Qwen2 (`models.qwen1`), for test_qwen1_load.py. GPU, 16 GB in bf16.

    python tests/integration/qwen1/converted.py runs/qwen1_load

- Run original.py first: the model runs on its token ids and keeps its positions, so the two sides line up exactly.
- The dtype is the original's (its file's metadata), so both sides always run in the same one.
- Also tokenizes each input with our own path (`Qwen1Adapter.load_tokenizer`, `qwen1.chat_prompt`).
  - Those ids are saved separately and only compared, so a tokenizer mismatch cannot hide a logits match.
- Saves <out>/converted.safetensors, per input i:
  - `ids.i`: the ids from our own tokenizer and chat format;
  - `logits.i`: logits at the original's kept positions, saved as fp32.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from emotion_neurons.config import Qwen1Model
from emotion_neurons.models.qwen1 import Qwen1Adapter, chat_prompt, convert

INPUTS = json.loads((Path(__file__).parent / "inputs.json").read_text())


def load(adapter: Qwen1Adapter, dtype: torch.dtype):
    """As `Qwen1Adapter.load`, which is fixed to bf16, in any dtype."""
    config = json.loads(adapter.download("config.json").read_text())
    index = json.loads(adapter.download("model.safetensors.index.json").read_text())
    shards = [adapter.download(f) for f in sorted(set(index["weight_map"].values()))]
    return convert(config, shards, dtype).to("cuda")


def our_ids(tokenizer) -> list[list[int]]:
    long = INPUTS["long_text"]
    texts = [chat_prompt(text) for text in INPUTS["instructions"]] + [long["paragraph"] * long["repeats"]]
    return [tokenizer(text).input_ids for text in texts]


def main():
    out = Path(sys.argv[1])
    original = load_file(str(out / "original.safetensors"))
    with safe_open(str(out / "original.safetensors"), "pt") as f:
        dtype_name = f.metadata()["dtype"]
    adapter = Qwen1Adapter(Qwen1Model(name=INPUTS["repo"], revision=INPUTS["revision"]))
    model = load(adapter, getattr(torch, dtype_name))
    tensors = {}
    for i, ids in enumerate(our_ids(adapter.load_tokenizer())):
        positions = original[f"positions.{i}"]
        with torch.no_grad():
            logits = model(input_ids=original[f"ids.{i}"][None].to("cuda"), use_cache=False).logits[0]
        tensors |= {f"ids.{i}": torch.tensor(ids), f"logits.{i}": logits[positions.to("cuda")].float().cpu().contiguous()}
        print(f"[input {i}] {len(ids)} tokens", flush=True)
    save_file(tensors, str(out / "converted.safetensors"), metadata={"dtype": dtype_name})
    print(f"[saved] {out / 'converted.safetensors'}")


if __name__ == "__main__":
    main()
