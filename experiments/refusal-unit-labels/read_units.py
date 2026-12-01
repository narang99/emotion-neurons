"""Activations of the first 10 MLP neurons of the post5 merged order, on refusal prompts and general text. GPU.

    python experiments/refusal-unit-labels/read_units.py

- Units: the first 10 MLP neurons of `refusal-multi-position/merged_post5`, in merged order (attention units skipped).
- Refusal prompts: the 128 + 128 train and 32 + 32 val instructions of the refusal paper, in Qwen's chat template.
  - Every token is read. The 5 post-instruction tokens are the last 5.
- General text: the corpora of the poles runs (fineweb-edu, TinyStories, UltraChat), 1M tokens each,
  past the 70k tokens per corpus that the poles read. Windows of 128 tokens, the first 4 left out later.
- One pass per batch up to layer 17: a hook on each needed `down_proj` keeps the 10 units; the last one stops the pass.
- Writes to runs/refusal-unit-labels/ (large, not committed):
  - prompts.json: per prompt, its category, split, text and token ids; prompt_acts.safetensors: [prompt token, unit];
  - text.json: per window, corpus, document and token ids; text_acts.safetensors: [window token, unit].
"""

import json
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from emotion_neurons.batching import batches
from emotion_neurons.config import CorpusConfig, InstructionsData, Qwen1Model
from emotion_neurons.datasets import example_set
from emotion_neurons.models import adapter_for
from emotion_neurons.models.qwen3 import StopForward, forward_until_stop, hooks
from emotion_neurons.pool import stored_blocks, unit_name
from emotion_neurons.texts import corpus_windows

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
SOURCE = HERE.parent / "refusal-multi-position"
OUT = Path("runs/refusal-unit-labels")
N_UNITS = 10
WINDOW = 128
BATCH = 64
CORPORA = [
    CorpusConfig(
        name="fineweb-edu", path="HuggingFaceFW/fineweb-edu", config="sample-10BT", skip_tokens=70_000, tokens=1_000_000
    ),
    CorpusConfig(name="tinystories", path="roneneldan/TinyStories", skip_tokens=70_000, tokens=1_000_000),
    CorpusConfig(
        name="ultrachat",
        path="HuggingFaceH4/ultrachat_200k",
        split="train_sft",
        field="messages",
        skip_tokens=70_000,
        tokens=1_000_000,
    ),
]


def first_mlp_units(n: int) -> list[dict]:
    t = load_file(str(SOURCE / "merged_post5" / "orders.safetensors"))
    blocks = stored_blocks(t)
    units = []
    for rank, (index, gain) in enumerate(zip(t["merged/order"].tolist(), t["merged/gain"].tolist())):
        u = unit_name(index, blocks)
        if u["writer"] == "mlp":
            units.append({"rank": rank, "layer": u["layer"], "neuron": u["neuron"], "gain": gain})
        if len(units) == n:
            return units


class UnitReader:
    """Reads the chosen neurons from the `down_proj` inputs, and stops the forward pass after the deepest layer."""

    def __init__(self, model, adapter, units: list[dict]):
        self.model = model
        self.layers = sorted({u["layer"] for u in units})
        self.columns = {layer: [(i, u["neuron"]) for i, u in enumerate(units) if u["layer"] == layer] for layer in self.layers}
        self.n = len(units)
        self.handles = [adapter.mlp(model, layer).down_proj.register_forward_pre_hook(self.hook(layer)) for layer in self.layers]
        self.acts: torch.Tensor | None = None

    def hook(self, layer: int):
        def read(_module, args):
            a = args[0]
            if self.acts is None:
                self.acts = a.new_zeros(*a.shape[:2], self.n, dtype=torch.float32)
            for slot, neuron in self.columns[layer]:
                self.acts[..., slot] = a[..., neuron].float()
            if layer == self.layers[-1]:
                raise StopForward

        return read

    def read(self, input_ids, attention_mask) -> torch.Tensor:
        self.acts = None
        forward_until_stop(self.model, input_ids, attention_mask)
        return self.acts

    def close(self):
        for h in self.handles:
            h.remove()


def read_rows(reader: UnitReader, rows: list[list[int]], pad_id: int, device) -> torch.Tensor:
    """[sum of row lengths, unit]: every real token of every row, rows in input order."""
    per_row: dict[int, torch.Tensor] = {}
    for batch in batches(rows, pad_id, BATCH, device):
        acts = reader.read(batch.input_ids, batch.attention_mask)
        for j, row in enumerate(batch.index):
            per_row[row] = acts[j, : len(rows[row])].cpu()
    return torch.cat([per_row[i] for i in range(len(rows))])


def refusal_prompts(tokenizer, adapter) -> list[dict]:
    raw = yaml.safe_load((SOURCE / "order_pos1.yaml").read_text())["data"]
    data = InstructionsData.model_validate(raw | {"instruction_positions": 0})
    prompts = example_set(data)
    return [
        {"category": e.category, "split": e.split, "text": e.text, "ids": prompts.render(e, tokenizer, adapter).input_ids}
        for e in prompts.examples()
    ]


def text_windows(tokenizer) -> list[dict]:
    windows = []
    for corpus in CORPORA:
        for doc, ids in corpus_windows(corpus, tokenizer, WINDOW, 32, seed=0):
            windows.append({"corpus": corpus.name, "doc": doc, "ids": ids})
        print(f"[corpus] {corpus.name}: {sum(w['corpus'] == corpus.name for w in windows)} windows", flush=True)
    return windows


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    units = first_mlp_units(N_UNITS)
    (OUT / "units.json").write_text(json.dumps(units, indent=1))
    print("[units]", units, flush=True)

    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    reader = UnitReader(model, adapter, units)

    prompts = refusal_prompts(tokenizer, adapter)
    acts = read_rows(reader, [p["ids"] for p in prompts], tokenizer.pad_token_id, model.device)
    (OUT / "prompts.json").write_text(json.dumps(prompts))
    save_file({"acts": acts.contiguous()}, str(OUT / "prompt_acts.safetensors"))
    print(f"[prompts] {len(prompts)} prompts, {acts.shape[0]} tokens, {time.time() - t0:.0f}s", flush=True)

    windows = text_windows(tokenizer)
    acts = read_rows(reader, [w["ids"] for w in windows], tokenizer.pad_token_id, model.device)
    (OUT / "text.json").write_text(json.dumps(windows))
    save_file({"acts": acts.contiguous()}, str(OUT / "text_acts.safetensors"))
    print(f"[text] {len(windows)} windows, {acts.shape[0]} tokens, {time.time() - t0:.0f}s", flush=True)
    reader.close()


if __name__ == "__main__":
    main()
