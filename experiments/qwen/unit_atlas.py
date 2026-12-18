"""Qwen3-8B: the MLP units that write one contrast of a neuron's input, read on WikiText. One step of circuit tracing.

    uv run python experiments/qwen/unit_atlas.py --step acts     # GPU: activations at every WikiText token
    uv run python experiments/qwen/unit_atlas.py --step atlas    # CPU: percentiles and the atlas, from the saved activations

- Units: the MLP units among the top `--top` of the contrast's greedy set (`neuron_input/<neuron>/<contrast>/sparse.csv`).
- `acts` writes `runs/qwen/unit_atlas/<neuron>/<contrast>/acts.safetensors` (about 12 MB, gitignored).
- `atlas` writes `atlas.md` and `units.json` next to the contrast's `sparse.csv`.
"""

import argparse
import json
from pathlib import Path

import torch
from neuron_input import MODEL, OUT, TEXT_BATCH, TEXT_CHUNKS, refusal_neuron
from safetensors.torch import load_file, save_file

from emotion_neurons.data import sample, wikitext_chunks
from emotion_neurons.medians import UnitKey, text_activations
from emotion_neurons.model import load, load_tokenizer
from emotion_neurons.neuron_input import HIGH_BAND, LOW_BANDS, NeuronSite
from emotion_neurons.sparse import Ranking, Unit
from emotion_neurons.unit_atlas import Groups, TextActs, atlas_markdown

RUNS = Path(__file__).parents[2] / "runs/qwen/unit_atlas"
BANDS = dict([HIGH_BAND, *LOW_BANDS.items()])
EXAMPLES = 12


def mlp_units(contrast: Path, top: int) -> list[UnitKey]:
    return [(u.kind, u.layer, u.index) for u in Ranking.load(contrast / "sparse.csv").greedy[:top] if u.kind == "mlp"]


def groups_of(contrast: str) -> Groups:
    high, low = contrast.split("_vs_")
    return Groups(high_name=high, high=BANDS[high], low_name=low, low=BANDS[low])


def save_acts(site: NeuronSite, units: list[UnitKey], path: Path, device: str) -> None:
    model, tokenizer = load(MODEL, device)
    rows = sample(wikitext_chunks(tokenizer), TEXT_CHUNKS, seed=0)
    target = ("mlp", site.layer, site.index)
    wanted = [Unit(*u, shift=0.0) for u in [*units, target]]
    acts = text_activations(model, wanted, rows, tokenizer.pad_token_id, TEXT_BATCH)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {"rows": torch.tensor(rows), "target": acts[target]}
    tensors |= {f"{kind}.{layer}.{index}": acts[kind, layer, index] for kind, layer, index in units}
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    print(f"[acts] {len(acts[target])} tokens, {len(units)} units -> {path}", flush=True)


def load_acts(path: Path, units: list[UnitKey]) -> TextActs:
    t = load_file(str(path))
    return TextActs(rows=t["rows"], target=t["target"], units={u: t[f"{u[0]}.{u[1]}.{u[2]}"] for u in units})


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
        save_acts(site, units, path, args.device)
    else:
        tokenizer = load_tokenizer(MODEL)
        markdown, readings = atlas_markdown(
            load_acts(path, units), site, groups_of(args.contrast), units, tokenizer.decode, EXAMPLES, seed=0
        )
        check_shifts(contrast, readings)
        (contrast / "atlas.md").write_text(markdown + "\n")
        (contrast / "units.json").write_text(json.dumps([r.model_dump() for r in readings], indent=1) + "\n")
        print(f"[atlas] {len(units)} units -> {contrast / 'atlas.md'}", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
