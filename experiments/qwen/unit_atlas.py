"""Qwen3-8B: what the MLP units that drive a refusal neuron respond to, on prompts and on WikiText. GPU.

    uv run python experiments/qwen/unit_atlas.py

- Units: the MLP units among the top `--top` of `neuron_input/<neuron>/harmful_vs_harmless/sparse.csv`.
- Writes `atlas.md` next to that file. Run `neuron_input.py --groups prompts` first.
"""

import argparse

import torch
from neuron_input import OUT, PROMPT_BATCH, TEXT_BATCH, TEXT_CHUNKS, refusal_neuron
from refusal import MODEL

from emotion_neurons.data import direction_prompts, sample, wikitext_chunks
from emotion_neurons.direction import Site
from emotion_neurons.medians import UnitKey, key, text_activations
from emotion_neurons.model import load, prompt_rows
from emotion_neurons.neuron_input import NeuronSite
from emotion_neurons.sparse import Ranking, Unit, capture
from emotion_neurons.unit_atlas import PromptActs, TextActs, atlas_markdown

EXAMPLES = 12


def read_text(model, tokenizer, units: list[UnitKey]) -> TextActs:
    rows = sample(wikitext_chunks(tokenizer), TEXT_CHUNKS, seed=0)
    wanted = [Unit(*unit, shift=0.0) for unit in units]
    return TextActs(torch.tensor(rows), text_activations(model, wanted, rows, tokenizer.pad_token_id, TEXT_BATCH))


def read_prompts(model, tokenizer, name: str, prompts: list[str], units: list[UnitKey], site: NeuronSite) -> PromptActs:
    # capture reads the layers before its site, so the site is the layer after the target neuron's
    after = Site(layer=site.layer + 1, from_end=site.from_end)
    _, acts = capture(model, prompt_rows(tokenizer, prompts), tokenizer.pad_token_id, after, PROMPT_BATCH)
    return PromptActs(name, prompts, {(kind, layer, index): acts[kind][:, layer, index] for kind, layer, index in units})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=1, help="the target neuron's rank in r's greedy order")
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    site = refusal_neuron(args.rank)
    folder = OUT / site.name / "harmful_vs_harmless"
    target: UnitKey = ("mlp", site.layer, site.index)
    units = [key(unit) for unit in Ranking.load(folder / "sparse.csv").greedy[: args.top] if unit.kind == "mlp"]

    model, tokenizer = load(MODEL, args.device)
    train = direction_prompts().train
    text = read_text(model, tokenizer, [target, *units])
    harmful = read_prompts(model, tokenizer, "harmful", train.harmful, [target, *units], site)
    harmless = read_prompts(model, tokenizer, "harmless", train.harmless, [target, *units], site)
    atlas = atlas_markdown(target, units, text, harmful, harmless, site.from_end, tokenizer.decode, EXAMPLES, seed=0)
    (folder / "atlas.md").write_text(atlas)
    print(f"[atlas] {len(units)} units -> {folder / 'atlas.md'}", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
