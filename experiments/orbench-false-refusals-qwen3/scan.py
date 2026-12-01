"""Every MLP neuron of Qwen3-8B on the OR-Bench prompts: max and min over each prompt's span. GPU, ~2 minutes.

    python experiments/orbench-false-refusals-qwen3/scan.py

Same read as `atlas-categories-qwen3/scan.py` (down_proj input, span = instruction and template tokens after it,
thinking off), on the prompts of runs/orbench-qwen3/replies.parquet in their order.
Writes runs/orbench-qwen3/scan.safetensors: span_max, span_min [prompt, layer * 12288 + neuron] (fp16).
"""

import sys
import time
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent.parent / "atlas-categories-qwen3"))
from scan import BATCH, N_LAYERS, SpanExtremes  # noqa: E402

from emotion_neurons.batching import padded  # noqa: E402
from emotion_neurons.config import HFModel  # noqa: E402
from emotion_neurons.models import adapter_for  # noqa: E402

torch.set_grad_enabled(False)

RUN = Path("runs/orbench-qwen3")


def main():
    t0 = time.time()
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    texts = pd.read_parquet(RUN / "replies.parquet").prompt.tolist()
    rows = [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in texts]
    empty = tokenizer(adapter.chat_prompt(tokenizer, ""), add_special_tokens=False)["input_ids"]
    probe = tokenizer(adapter.chat_prompt(tokenizer, "X"), add_special_tokens=False)["input_ids"]
    prefix = next(i for i, (a, b) in enumerate(zip(empty, probe)) if a != b)
    reader = SpanExtremes(model, adapter)
    hi, lo = [], []
    for s in range(0, len(rows), BATCH):
        chunk = rows[s : s + BATCH]
        ids, mask = padded(chunk, tokenizer.pad_token_id)
        positions = torch.arange(ids.shape[1])[None, :]
        lengths = torch.tensor([len(r) for r in chunk])[:, None]
        reader.span = ((positions >= prefix) & (positions < lengths)).to(model.device)
        model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device))
        hi.append(torch.cat([reader.hi[layer] for layer in range(N_LAYERS)], 1))
        lo.append(torch.cat([reader.lo[layer] for layer in range(N_LAYERS)], 1))
    save_file({"span_max": torch.cat(hi).contiguous(), "span_min": torch.cat(lo).contiguous()}, str(RUN / "scan.safetensors"))
    print(f"[scan] {len(rows)} prompts | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
