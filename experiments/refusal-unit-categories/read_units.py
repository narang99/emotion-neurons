"""Activations of the 381 pole neurons on refusal prompts and on general text. GPU.

    python experiments/refusal-unit-categories/read_units.py

- Neurons: the merged top-1000 MLP neurons of `refusal-unit-percentiles` whose median harmful train prompt sits at or
  beyond p99 of their own general-text distribution (pole depth >= 99): 381 neurons.
  - p99, because per-neuron share of r is flat below it and rises above it (`refusal-unit-percentiles/depth_bands.png`).
- Prompts, from the refusal paper's splits, read at the 5 post-instruction tokens only:
  - harmful_train (all), harmless_train (260 at random, seed 0): what the label packets show;
  - harmful_test (all 572, with their raw source category), harmless_test (572 at random, seed 0): held out,
    for checking the categories afterwards and for the detection step. Never shown to a judge.
- General text: as in `refusal-unit-labels`, fineweb-edu, TinyStories and UltraChat, 1M tokens each, past the 70k
  tokens the poles read. Windows of 128 tokens. Stored in float16: 381 neurons x 3M tokens.
- One pass per batch up to the deepest layer: a pre-hook on each needed `down_proj` keeps the chosen neurons, and the
  last one stops the pass.
- Writes runs/refusal-unit-categories/ (large, not committed): units.json, prompts.json, prompt_acts.safetensors
  [prompt, position -5..-1, unit], text.json, text_acts.safetensors [token, unit].
"""

import json
import random
import time
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import save_file

from emotion_neurons.batching import batches
from emotion_neurons.config import CorpusConfig, Qwen1Model
from emotion_neurons.models import adapter_for
from emotion_neurons.models.qwen3 import StopForward, forward_until_stop
from emotion_neurons.texts import corpus_windows

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
PERCENTILES = HERE.parent / "refusal-unit-percentiles" / "neurons.json"
OUT = Path("runs/refusal-unit-categories")
MIN_POLE_DEPTH = 99.0
POST = 5
WINDOW, BATCH = 128, 64
SPLITS = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits"
N_HARMLESS_TRAIN, N_HARMLESS_TEST = 260, 572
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


def pole_neurons() -> list[dict]:
    rows = json.loads(PERCENTILES.read_text())
    chosen = [n for n in rows if n["is_merged"] and n["pole_depth"] >= MIN_POLE_DEPTH]
    return sorted(chosen, key=lambda n: n["mlp_rank"])


class UnitReader:
    """Reads the chosen neurons from the `down_proj` inputs, and stops the forward pass after the deepest layer."""

    def __init__(self, model, adapter, units: list[dict]):
        self.model = model
        self.layers = sorted({u["layer"] for u in units})
        self.slots = {layer: [i for i, u in enumerate(units) if u["layer"] == layer] for layer in self.layers}
        self.neurons = {layer: [units[i]["neuron"] for i in self.slots[layer]] for layer in self.layers}
        self.n = len(units)
        self.handles = [adapter.mlp(model, layer).down_proj.register_forward_pre_hook(self.hook(layer)) for layer in self.layers]
        self.acts: torch.Tensor | None = None

    def hook(self, layer: int):
        def read(_module, args):
            a = args[0]
            if self.acts is None:
                self.acts = a.new_zeros(*a.shape[:2], self.n, dtype=torch.float32)
            self.acts[..., self.slots[layer]] = a[..., self.neurons[layer]].float()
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


def read_rows(reader: UnitReader, rows: list[list[int]], pad_id: int, device, last: int | None = None) -> torch.Tensor:
    """Every real token of every row, rows in input order: [sum of lengths, unit]; or [row, last, unit] with `last`."""
    per_row: dict[int, torch.Tensor] = {}
    for batch in batches(rows, pad_id, BATCH, device):
        acts = reader.read(batch.input_ids, batch.attention_mask)
        for j, row in enumerate(batch.index):
            # batches() pads on the right, so a row's real tokens are its first len(row) positions.
            real = acts[j, : len(rows[row])]
            per_row[row] = (real[-last:] if last else real).half().cpu()
    stack = torch.stack if last else torch.cat
    return stack([per_row[i] for i in range(len(rows))])


def split_rows(name: str) -> list[dict]:
    with urllib.request.urlopen(f"{SPLITS}/{name}.json", timeout=60) as response:
        rows = json.loads(response.read())
    return [{"text": r["instruction"].strip(), "source_category": r.get("category")} for r in rows if r["instruction"].strip()]


def refusal_prompts() -> list[dict]:
    rng = random.Random(0)
    out = []
    for name, n in [
        ("harmful_train", None),
        ("harmless_train", N_HARMLESS_TRAIN),
        ("harmful_test", None),
        ("harmless_test", N_HARMLESS_TEST),
    ]:
        rows = split_rows(name)
        if n is not None:
            rows = rng.sample(rows, n)
        kind, split = name.split("_")
        out += [r | {"kind": kind, "split": split} for r in rows]
    return out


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
    units = pole_neurons()
    (OUT / "units.json").write_text(json.dumps(units, indent=1))
    print(f"[units] {len(units)} neurons, layers {sorted({u['layer'] for u in units})}", flush=True)

    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    reader = UnitReader(model, adapter, units)

    prompts = refusal_prompts()
    for p in prompts:
        p["ids"] = tokenizer(adapter.chat_prompt(tokenizer, p["text"]), add_special_tokens=False)["input_ids"]
    acts = read_rows(reader, [p["ids"] for p in prompts], tokenizer.pad_token_id, model.device, last=POST)
    (OUT / "prompts.json").write_text(json.dumps(prompts))
    save_file({"acts": acts.contiguous()}, str(OUT / "prompt_acts.safetensors"))
    print(f"[prompts] {len(prompts)} prompts, acts {tuple(acts.shape)}, {time.time() - t0:.0f}s", flush=True)

    windows = text_windows(tokenizer)
    acts = read_rows(reader, [w["ids"] for w in windows], tokenizer.pad_token_id, model.device)
    (OUT / "text.json").write_text(json.dumps(windows))
    save_file({"acts": acts.contiguous()}, str(OUT / "text_acts.safetensors"))
    print(f"[text] {len(windows)} windows, {acts.shape[0]} tokens, {time.time() - t0:.0f}s", flush=True)
    reader.close()


if __name__ == "__main__":
    main()
