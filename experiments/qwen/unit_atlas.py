"""Qwen3-8B: the MLP units that write one contrast of a neuron's input, read on WikiText. One step of circuit tracing.

    uv run python experiments/qwen/unit_atlas.py --step acts     # GPU: activations at every WikiText token
    uv run python experiments/qwen/unit_atlas.py --step atlas    # CPU: percentiles and the atlas, from the saved activations

- Units: the MLP units among the top `--top` of the contrast's greedy set (`neuron_input/<neuron>/<contrast>/sparse.csv`).
- `--contrast harmful_vs_harmless` reads the units on the direction's train prompts too, at r's token.
- `acts` writes `runs/qwen/unit_atlas/<neuron>/<contrast>/acts.safetensors` (12 to 30 MB, gitignored).
- `atlas` writes `atlas.md` and `units.json` next to the contrast's `sparse.csv`.
"""

import argparse
import json
from pathlib import Path

import torch
from neuron_input import MODEL, OUT, PROMPT_BATCH, TEXT_BATCH, TEXT_CHUNKS, refusal_neuron
from safetensors.torch import load_file, save_file

from emotion_neurons.data import CATEGORIES, direction_prompts, sample, wikitext_chunks
from emotion_neurons.direction import Site
from emotion_neurons.medians import UnitKey, text_activations
from emotion_neurons.model import load, load_tokenizer, prompt_rows
from emotion_neurons.neuron_input import HIGH_BAND, LOW_BANDS, NeuronSite
from emotion_neurons.sparse import Ranking, Unit, capture
from emotion_neurons.unit_atlas import Groups, PromptActs, TextActs, UnitReading, atlas_markdown, prompt_atlas_markdown

RUNS = Path(__file__).parents[2] / "runs/qwen/unit_atlas"
BANDS = dict([HIGH_BAND, *LOW_BANDS.items()])
PROMPTS = "harmful_vs_harmless"
EXAMPLES = 12


def mlp_units(contrast: Path, top: int) -> list[UnitKey]:
    return [(u.kind, u.layer, u.index) for u in Ranking.load(contrast / "sparse.csv").greedy[:top] if u.kind == "mlp"]


def groups_of(contrast: str) -> Groups:
    high, low = contrast.split("_vs_")
    return Groups(high_name=high, high=BANDS[high], low_name=low, low=BANDS[low])


def prompt_acts(model, tokenizer, site: NeuronSite, units: list[UnitKey]) -> dict[str, torch.Tensor]:
    """`<category>.<unit>`: the unit's activation on each train prompt, at r's token."""
    tensors = {}
    for category in CATEGORIES:
        rows = prompt_rows(tokenizer, getattr(direction_prompts().train, category))
        # capture reads the layers before its site, so the site is the layer after the target neuron's
        after = Site(layer=site.layer + 1, from_end=site.from_end)
        _, acts = capture(model, rows, tokenizer.pad_token_id, after, PROMPT_BATCH)
        tensors |= {f"{category}.{tensor_name(u)}": acts[u[0]][:, u[1], u[2]] for u in units}
    return tensors


def tensor_name(unit: UnitKey) -> str:
    return ".".join(map(str, unit))


def save_acts(site: NeuronSite, units: list[UnitKey], path: Path, with_prompts: bool, device: str) -> None:
    model, tokenizer = load(MODEL, device)
    rows = sample(wikitext_chunks(tokenizer), TEXT_CHUNKS, seed=0)
    target = ("mlp", site.layer, site.index)
    wanted = [Unit(*u, shift=0.0) for u in [*units, target]]
    acts = text_activations(model, wanted, rows, tokenizer.pad_token_id, TEXT_BATCH)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {"rows": torch.tensor(rows), "target": acts[target]}
    tensors |= {tensor_name(u): acts[u] for u in units}
    if with_prompts:
        tensors |= prompt_acts(model, tokenizer, site, [*units, target])
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    print(f"[acts] {len(acts[target])} tokens, {len(units)} units -> {path}", flush=True)


def load_acts(path: Path, units: list[UnitKey]) -> TextActs:
    t = load_file(str(path))
    return TextActs(rows=t["rows"], target=t["target"], units={u: t[tensor_name(u)] for u in units})


def load_prompt_acts(path: Path, site: NeuronSite, units: list[UnitKey]) -> list[PromptActs]:
    """The harmful, then the harmless prompts."""
    t = load_file(str(path))
    train = direction_prompts().train
    target = tensor_name(("mlp", site.layer, site.index))
    return [
        PromptActs(
            name=category,
            prompts=getattr(train, category),
            target=t[f"{category}.{target}"],
            units={u: t[f"{category}.{tensor_name(u)}"] for u in units},
        )
        for category in CATEGORIES
    ]


def atlas(site: NeuronSite, contrast: str, units: list[UnitKey], path: Path) -> tuple[str, list[UnitReading]]:
    decode = load_tokenizer(MODEL).decode
    text = load_acts(path, units)
    if contrast == PROMPTS:
        harmful, harmless = load_prompt_acts(path, site, units)
        return prompt_atlas_markdown(text, harmful, harmless, site, units, decode, EXAMPLES, seed=0)
    return atlas_markdown(text, site, groups_of(contrast), units, decode, EXAMPLES, seed=0)


def check_shifts(contrast: Path, readings) -> None:
    """Δā recomputed from the saved activations must match the shift the greedy search used."""
    saved = {u.name: u.shift for u in Ranking.load(contrast / "sparse.csv").greedy}
    worst = max(abs(r.shift - saved[r.name]) for r in readings)
    print(f"[check] largest Δā gap against sparse.csv: {worst:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["acts", "atlas"], required=True)
    parser.add_argument("--rank", type=int, default=1, help="the target neuron's rank in r's greedy set")
    parser.add_argument("--contrast", default="lt0.05_vs_p50")
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    site = refusal_neuron(args.rank)
    neuron = f"L{site.layer}_{site.index}"
    contrast = OUT / neuron / args.contrast
    units = mlp_units(contrast, args.top)
    path = RUNS / neuron / args.contrast / "acts.safetensors"
    if args.step == "acts":
        save_acts(site, units, path, args.contrast == PROMPTS, args.device)
    else:
        markdown, readings = atlas(site, args.contrast, units, path)
        check_shifts(contrast, readings)
        (contrast / "atlas.md").write_text(markdown + "\n")
        (contrast / "units.json").write_text(json.dumps([r.model_dump() for r in readings], indent=1) + "\n")
        print(f"[atlas] {len(units)} units -> {contrast / 'atlas.md'}", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
