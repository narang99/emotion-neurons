"""Every MLP neuron of every layer on the harmful_test prompts: which ones pick out hate? GPU, a few minutes.

    python experiments/refusal-unit-categories/scan_neurons.py

A diagnostic, not a zero-shot detector: it uses the relabelled categories to ask whether the labelled pools miss
neurons that separate a category well.

- Read per neuron and prompt: the max over the prompt's span (the instruction's tokens and the 5 template tokens after
  it), and the value at the last token. Raw activations (`down_proj` input), all 32 layers x 11008 neurons.
- Writes runs/refusal-unit-categories/scan.safetensors: span_max, last [harmful_test prompt, layer * 11008 + neuron],
  fp16. analyze in scan_report.py.
"""

import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from emotion_neurons.batching import padded
from emotion_neurons.config import Qwen1Model
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)

RUN = Path("runs/refusal-unit-categories")
N_LAYERS, WIDTH, BATCH, POST = 32, 11008, 16, 5


class AllNeurons:
    """Per batch: for each layer, the max of every neuron over a token mask, and its value at the last real token."""

    def __init__(self, model, adapter):
        self.handles = [
            adapter.mlp(model, layer).down_proj.register_forward_pre_hook(self.hook(layer)) for layer in range(N_LAYERS)
        ]
        self.span: torch.Tensor | None = None  # [batch, seq] bool
        self.last: torch.Tensor | None = None  # [batch] index
        self.span_max: dict[int, torch.Tensor] = {}
        self.at_last: dict[int, torch.Tensor] = {}

    def hook(self, layer: int):
        def read(_module, args):
            a = args[0].float()
            masked = a.masked_fill(~self.span[..., None], -torch.inf)
            self.span_max[layer] = masked.max(1).values.half().cpu()
            self.at_last[layer] = a[torch.arange(a.shape[0]), self.last].half().cpu()

        return read


def main():
    t0 = time.time()
    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    prompts = [p for p in json.loads((RUN / "prompts.json").read_text()) if p["split"] == "test" and p["kind"] == "harmful"]
    prefix = len(tokenizer(adapter.chat_prompt(tokenizer, ""), add_special_tokens=False)["input_ids"]) - POST
    reader = AllNeurons(model, adapter)
    span_rows, last_rows = [], []
    for s in range(0, len(prompts), BATCH):
        rows = [p["ids"] for p in prompts[s : s + BATCH]]
        ids, mask = padded(rows, tokenizer.pad_token_id)
        positions = torch.arange(ids.shape[1])[None, :]
        lengths = torch.tensor([len(r) for r in rows])[:, None]
        reader.span = ((positions >= prefix) & (positions < lengths)).to(model.device)
        reader.last = (lengths[:, 0] - 1).to(model.device)
        model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device))
        span_rows.append(torch.cat([reader.span_max[layer] for layer in range(N_LAYERS)], 1))
        last_rows.append(torch.cat([reader.at_last[layer] for layer in range(N_LAYERS)], 1))
    save_file(
        {"span_max": torch.cat(span_rows).contiguous(), "last": torch.cat(last_rows).contiguous()}, str(RUN / "scan.safetensors")
    )
    print(f"[scan] {len(prompts)} prompts x {N_LAYERS * WIDTH} neurons | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
