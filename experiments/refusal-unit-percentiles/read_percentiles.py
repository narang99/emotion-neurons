"""Where refusal neurons sit in their own activation distribution on harmful and harmless prompts. GPU.

    python experiments/refusal-unit-percentiles/read_percentiles.py

- Neurons: the first 1000 MLP neurons of `refusal-multi-position/merged_post5`, and 1000 random MLP neurons of
  layers 0-17 (seed 0) as a reference. The two sets may overlap.
- General text: 1M tokens (fineweb-edu, TinyStories, UltraChat, 333k each, past the 70k tokens the poles read),
  windows of 128, the first 4 tokens of each left out. Each neuron's values are kept sorted, so any activation maps
  to its exact percentile. The stored poles stop at p99, too coarse for the top end.
- Prompts: the 128 + 128 train instructions, activations at the 5 post-instruction tokens.
- Writes runs/refusal-unit-percentiles/ (sorted text values, large) and, here, neurons.safetensors:
  - `neurons/layer`, `neurons/neuron`, `neurons/is_merged` (1: from the merged order), `neurons/mlp_rank`;
  - `prompts/acts` [prompt, position -5..-1, neuron], `prompts/is_harmful` [prompt];
  - `prompts/percentile` [prompt, position, neuron]: each prompt activation as a percentile (0-100) of the
    neuron's general-text distribution;
  - `text/quantiles` [101 + 4, neuron]: p0, p1, ..., p100, then p0.1, p0.01, p99.9, p99.99.
"""

import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from emotion_neurons.batching import batches
from emotion_neurons.config import CorpusConfig, InstructionsData, Qwen1Model
from emotion_neurons.datasets import example_set
from emotion_neurons.models import adapter_for
from emotion_neurons.models.qwen3 import StopForward, forward_until_stop
from emotion_neurons.pool import stored_blocks, unit_name
from emotion_neurons.texts import corpus_windows

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
SOURCE = HERE.parent / "refusal-multi-position"
OUT = Path("runs/refusal-unit-percentiles")
N_MERGED, N_RANDOM = 1000, 1000
MLP_WIDTH, POOL_LAYERS = 11008, 18
POST = 5
WINDOW, SKIP_FIRST, BATCH = 128, 4, 64
TOKENS_PER_CORPUS = 333_000
CORPORA = [
    CorpusConfig(
        name="fineweb-edu", path="HuggingFaceFW/fineweb-edu", config="sample-10BT", skip_tokens=70_000, tokens=TOKENS_PER_CORPUS
    ),
    CorpusConfig(name="tinystories", path="roneneldan/TinyStories", skip_tokens=70_000, tokens=TOKENS_PER_CORPUS),
    CorpusConfig(
        name="ultrachat",
        path="HuggingFaceH4/ultrachat_200k",
        split="train_sft",
        field="messages",
        skip_tokens=70_000,
        tokens=TOKENS_PER_CORPUS,
    ),
]
EXTRA_QUANTILES = [0.001, 0.0001, 0.999, 0.9999]


def chosen_neurons() -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """(layer, neuron) pairs, whether each is from the merged order, and its rank among the merged MLP neurons (-1 if random)."""
    t = load_file(str(SOURCE / "merged_post5" / "orders.safetensors"))
    blocks = stored_blocks(t)
    merged = []
    for index in t["merged/order"].tolist():
        u = unit_name(index, blocks)
        if u["writer"] == "mlp":
            merged.append((u["layer"], u["neuron"]))
        if len(merged) == N_MERGED:
            break
    g = torch.Generator().manual_seed(0)
    flat = torch.randperm(POOL_LAYERS * MLP_WIDTH, generator=g)[:N_RANDOM].tolist()
    random = [(i // MLP_WIDTH, i % MLP_WIDTH) for i in flat]
    neurons = merged + random
    return neurons, [1] * len(merged) + [0] * len(random), list(range(len(merged))) + [-1] * len(random)


class NeuronReader:
    """Keeps the chosen neurons from each layer's `down_proj` input; stops the pass after the deepest layer."""

    def __init__(self, model, adapter, neurons: list[tuple[int, int]]):
        self.model = model
        self.n = len(neurons)
        self.layers = sorted({layer for layer, _ in neurons})
        self.slots = {
            layer: (
                torch.tensor([i for i, (l, _) in enumerate(neurons) if l == layer]),
                torch.tensor([n for l, n in neurons if l == layer]),
            )
            for layer in self.layers
        }
        self.handles = [adapter.mlp(model, layer).down_proj.register_forward_pre_hook(self.hook(layer)) for layer in self.layers]
        self.acts: torch.Tensor | None = None

    def hook(self, layer: int):
        slots, columns = self.slots[layer]

        def read(_module, args):
            a = args[0]
            if self.acts is None:
                self.acts = a.new_zeros(*a.shape[:2], self.n, dtype=torch.float32)
            self.acts[..., slots.to(a.device)] = a[..., columns.to(a.device)].float()
            if layer == self.layers[-1]:
                raise StopForward

        return read

    def read(self, input_ids, attention_mask) -> torch.Tensor:
        self.acts = None
        forward_until_stop(self.model, input_ids, attention_mask)
        return self.acts


def text_values(reader: NeuronReader, tokenizer, device) -> torch.Tensor:
    """[token, neuron] over the general text, the first SKIP_FIRST tokens of each window left out."""
    windows = [ids for corpus in CORPORA for _, ids in corpus_windows(corpus, tokenizer, WINDOW, 32, seed=0)]
    rows = []
    for batch in batches(windows, tokenizer.pad_token_id, BATCH, device):
        acts = reader.read(batch.input_ids, batch.attention_mask)
        keep = batch.attention_mask.bool()
        keep[:, :SKIP_FIRST] = False
        rows.append(acts[keep].cpu())
    return torch.cat(rows)


def prompt_values(reader: NeuronReader, tokenizer, adapter, device) -> tuple[torch.Tensor, torch.Tensor]:
    """([prompt, POST, neuron] at the post-instruction tokens, is_harmful [prompt]) for the train prompts."""
    raw = yaml.safe_load((SOURCE / "order_pos1.yaml").read_text())["data"]
    prompts = example_set(InstructionsData.model_validate(raw | {"instruction_positions": 0}))
    train = [e for e in prompts.examples() if e.split == "train"]
    rows = [prompts.render(e, tokenizer, adapter).input_ids for e in train]
    out = torch.zeros(len(rows), POST, reader.n)
    for batch in batches(rows, tokenizer.pad_token_id, BATCH, device):
        acts = reader.read(batch.input_ids, batch.attention_mask)
        for j, row in enumerate(batch.index):
            end = len(rows[row])
            out[row] = acts[j, end - POST : end].cpu()
    return out, torch.tensor([e.category == "harmful" for e in train])


def percentiles(sorted_values: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Percentile (0-100) of each value in its neuron's sorted column. values: [..., neuron]."""
    flat = values.reshape(-1, values.shape[-1])
    out = torch.empty_like(flat)
    for n in range(flat.shape[1]):
        out[:, n] = torch.searchsorted(sorted_values[:, n].contiguous(), flat[:, n].contiguous()).float()
    return (100 * out / sorted_values.shape[0]).reshape(values.shape)


def quantile_grid(sorted_values: torch.Tensor) -> torch.Tensor:
    qs = [q / 100 for q in range(101)] + EXTRA_QUANTILES
    idx = torch.tensor([min(int(q * len(sorted_values)), len(sorted_values) - 1) for q in qs])
    return sorted_values[idx]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neurons, is_merged, mlp_rank = chosen_neurons()
    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    reader = NeuronReader(model, adapter, neurons)

    acts, is_harmful = prompt_values(reader, tokenizer, adapter, model.device)
    print(f"[prompts] {acts.shape} | {time.time() - t0:.0f}s", flush=True)
    text = text_values(reader, tokenizer, model.device)
    print(f"[text] {text.shape[0]} tokens | {time.time() - t0:.0f}s", flush=True)
    sorted_text = text.sort(dim=0).values
    del text
    save_file({"sorted": sorted_text.half().contiguous()}, str(OUT / "sorted_text.safetensors"))

    save_file(
        {
            "neurons/layer": torch.tensor([l for l, _ in neurons]),
            "neurons/neuron": torch.tensor([n for _, n in neurons]),
            "neurons/is_merged": torch.tensor(is_merged),
            "neurons/mlp_rank": torch.tensor(mlp_rank),
            "prompts/acts": acts.contiguous(),
            "prompts/is_harmful": is_harmful,
            "prompts/percentile": percentiles(sorted_text, acts).contiguous(),
            "text/quantiles": quantile_grid(sorted_text).contiguous(),
        },
        str(HERE / "neurons.safetensors"),
    )
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
