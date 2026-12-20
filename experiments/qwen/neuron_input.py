"""Qwen3-8B: which units drive a top refusal neuron. GPU.

    uv run python experiments/qwen/neuron_input.py --groups prompts   # harmful minus harmless prompts, at r's token
    uv run python experiments/qwen/neuron_input.py --groups chat      # extreme minus middle chat tokens (`chat_tokens.py`)

- `--rank` picks the neuron by its rank in refusal/sparse.csv. The default is 1.
- Writes `neuron_input/L<layer>_<index>/<high>_vs_<low>/`: `curve.json`, `sparse.csv`, `direction.safetensors`.
  - `chat` also writes `token_counts.json`.
"""

import argparse
import gc
import json
from pathlib import Path

import torch
from refusal import HERE, MODEL
from safetensors.torch import save_file

from emotion_neurons.chat_tokens import chat_token_means, match_counts, neuron_at_chat_tokens, split, token_counts
from emotion_neurons.data import arditi_split, direction_prompts, sample, wikitext_chunks
from emotion_neurons.medians import text_activations
from emotion_neurons.model import load, post_instruction_tokens, prompt_rows
from emotion_neurons.neuron_input import GroupMeans, NeuronSite, Weights, prompt_means, trace
from emotion_neurons.sparse import Ranking, Unit

REFUSAL = HERE / "refusal"
OUT = HERE / "neuron_input"
GREEDY_STEPS = 1000
TEXT_CHUNKS = 800
"""WikiText-2 chunks of 256 tokens, about 200k tokens, as for the medians."""
HARMLESS_PROMPTS = 2000
"""For `chat`. Few harmless chat tokens fall in a band as narrow as p45 to p55."""
PROMPT_BATCH, TEXT_BATCH = 16, 4


def refusal_neuron(rank: int) -> NeuronSite:
    """The MLP neuron at `rank` of r's greedy order, read at r's token."""
    unit = Ranking.load(REFUSAL / "sparse.csv").greedy[rank - 1]
    assert unit.kind == "mlp", f"rank {rank} is {unit.name}, not an MLP neuron"
    from_end = json.loads((REFUSAL / "direction.json").read_text())["choice"]["from_end"]
    return NeuronSite(layer=unit.layer, index=unit.index, from_end=from_end)


def harmful_and_harmless(model, tokenizer, site: NeuronSite) -> tuple[GroupMeans, GroupMeans]:
    """The prompts r was computed from, at r's token."""
    train = direction_prompts().train

    def means(name: str, prompts: list[str]) -> GroupMeans:
        return prompt_means(model, name, prompt_rows(tokenizer, prompts), tokenizer.pad_token_id, site, PROMPT_BATCH)

    return means("harmful", train.harmful), means("harmless", train.harmless)


def neuron_on_wikitext(model, tokenizer, site: NeuronSite) -> torch.Tensor:
    rows = sample(wikitext_chunks(tokenizer), TEXT_CHUNKS, seed=0)
    neuron = Unit("mlp", site.layer, site.index, shift=0.0)
    [values] = text_activations(model, [neuron], rows, tokenizer.pad_token_id, TEXT_BATCH).values()
    return values


def extreme_and_middle(model, tokenizer, site: NeuronSite) -> tuple[GroupMeans, GroupMeans]:
    """The harmful prompts r was computed from, and a larger sample of harmless ones, at the chat tokens."""
    tokens = post_instruction_tokens(tokenizer)
    pad_id = tokenizer.pad_token_id
    harmful_rows = prompt_rows(tokenizer, direction_prompts().train.harmful)
    harmless_rows = prompt_rows(tokenizer, sample(arditi_split("harmless_train"), HARMLESS_PROMPTS, seed=0))
    harmful = neuron_at_chat_tokens(model, harmful_rows, len(tokens), pad_id, site, PROMPT_BATCH)
    harmless = neuron_at_chat_tokens(model, harmless_rows, len(tokens), pad_id, site, PROMPT_BATCH)

    extreme, middle = split(harmful, harmless, neuron_on_wikitext(model, tokenizer, site))
    kept_extreme, kept_middle = match_counts(extreme, middle, seed=0)
    high = chat_token_means(model, "harmful_lt0.1", harmful_rows, kept_extreme, pad_id, site, PROMPT_BATCH)
    low = chat_token_means(model, "harmless_p45-55", harmless_rows, kept_middle, pad_id, site, PROMPT_BATCH)

    counts = [count.model_dump() for count in token_counts(tokens, harmful, harmless, extreme, middle)]
    (contrast_folder(site, high, low) / "token_counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    return high, low


def contrast_folder(site: NeuronSite, high: GroupMeans, low: GroupMeans) -> Path:
    folder = OUT / site.name / f"{high.name}_vs_{low.name}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def trace_and_save(weights: Weights, high: GroupMeans, low: GroupMeans, site: NeuronSite, device: str) -> None:
    curve, ranking, target = trace(weights, high, low, site, steps=GREEDY_STEPS, seed=0, device=device)
    folder = contrast_folder(site, high, low)
    (folder / "curve.json").write_text(curve.model_dump_json() + "\n")
    ranking.save(folder / "sparse.csv")
    save_file({"direction": target.float().contiguous()}, str(folder / "direction.safetensors"))
    print(f"[{folder.name}] n {curve.n}, actual {curve.actual}, on the target {curve.on_target:.2f}", flush=True)
    print(f"[{folder.name}] top 10 {[unit.name for unit in ranking.greedy[:10]]}", flush=True)


GROUPS = {"prompts": harmful_and_harmless, "chat": extreme_and_middle}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", choices=list(GROUPS), required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    site = refusal_neuron(args.rank)
    model, tokenizer = load(MODEL, args.device)
    high, low = GROUPS[args.groups](model, tokenizer, site)
    weights = Weights.of(model, site)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    trace_and_save(weights, high, low, site, args.device)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
