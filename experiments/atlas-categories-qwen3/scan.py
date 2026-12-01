"""Every MLP neuron of Qwen3-8B on the harmful_test prompts: max and min over each prompt's span. GPU, a few minutes.

    python experiments/atlas-categories-qwen3/scan.py

- Neuron activation: the input of `down_proj` (silu(gate) * up), as in the neuron-lens atlas. Pole +1 reads the
  activation, pole -1 its negative, so a pole's firing is the max of +x (pole +1) or of -x (pole -1).
- Span: the instruction's tokens and the template tokens after it (Qwen3 chat template, thinking off: the assistant
  turn opens with an empty think block). The prefix length comes from rendering an empty instruction.
- Prompts: the refusal paper's harmful_test (572), in the order of data/refusal/harmful_test_relabelled.json.
- Writes runs/qwen3-atlas/scan.safetensors: span_max, span_min [prompt, layer * 12288 + neuron] (fp16).
"""

import json
import time
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import save_file

from emotion_neurons.batching import padded
from emotion_neurons.config import HFModel
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)

OUT = Path("runs/qwen3-atlas")
LABELS = Path("data/refusal/harmful_test_relabelled.json")
SPLIT = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/harmful_test.json"
N_LAYERS, WIDTH, BATCH = 36, 12288, 16


class SpanExtremes:
    """Per batch and layer: the max and min of every neuron over a token mask."""

    def __init__(self, model, adapter):
        self.handles = [
            adapter.mlp(model, layer).down_proj.register_forward_pre_hook(self.hook(layer)) for layer in range(N_LAYERS)
        ]
        self.span: torch.Tensor | None = None
        self.hi: dict[int, torch.Tensor] = {}
        self.lo: dict[int, torch.Tensor] = {}

    def hook(self, layer: int):
        def read(_module, args):
            a = args[0].float()
            keep = self.span[..., None]
            self.hi[layer] = a.masked_fill(~keep, -torch.inf).max(1).values.half().cpu()
            self.lo[layer] = a.masked_fill(~keep, torch.inf).min(1).values.half().cpu()

        return read


def harmful_test_texts() -> list[str]:
    with urllib.request.urlopen(SPLIT, timeout=60) as r:
        rows = [x["instruction"].strip() for x in json.loads(r.read()) if x["instruction"].strip()]
    labelled = json.loads(LABELS.read_text())
    assert [x["text"] for x in labelled] == rows, "harmful_test order differs from the relabelled file"
    return rows


def main():
    t0 = time.time()
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    texts = harmful_test_texts()
    rows = [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in texts]
    empty = tokenizer(adapter.chat_prompt(tokenizer, ""), add_special_tokens=False)["input_ids"]
    probe = tokenizer(adapter.chat_prompt(tokenizer, "X"), add_special_tokens=False)["input_ids"]
    prefix = next(i for i, (a, b) in enumerate(zip(empty, probe)) if a != b)  # first token where the instruction goes
    print(f"[template] prefix {prefix} tokens; example: {tokenizer.decode(rows[0])!r}", flush=True)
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
    save_file({"span_max": torch.cat(hi).contiguous(), "span_min": torch.cat(lo).contiguous()}, str(OUT / "scan.safetensors"))
    print(f"[scan] {len(rows)} prompts x {N_LAYERS * WIDTH} neurons | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
