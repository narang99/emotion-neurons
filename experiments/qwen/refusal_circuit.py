"""Qwen3-8B: a chain back from the top refusal neuron, each step to the MLP neuron that builds most of its input. GPU.

    uv run python experiments/qwen/refusal_circuit.py

- Root: mlp L21 #9986, rank 1 of r's greedy order. Groups: harmful and harmless train prompts, at r's token.
- The walk stops after it traces a node in layer `LAST_LAYER` or below (`emotion_neurons.circuit`).
- Writes `refusal_circuit/`:
  - `walk.json`: the nodes in walk order;
  - per node, `L<layer>_<index>/`:
    - `<pool>/curve.json`, `<pool>/sparse.csv` for the pools all, mlp and attn;
    - `direction.safetensors`: the whole input, harmful minus harmless;
    - `percentiles.json`: the top `PERCENTILE_TOP` units of the every-writer order, as WikiText percentiles;
    - `atlas.md`: `unit_atlas` for the MLP units in the top `ATLAS_TOP` of that order.
"""

import argparse
import json
from functools import partial

from neuron_input import GREEDY_STEPS, HERE, harmful_and_harmless, refusal_neuron
from refusal import MODEL
from safetensors.torch import save_file
from unit_atlas import EXAMPLES, read_prompts, read_text

from emotion_neurons.circuit import Node, unit_percentiles, walk
from emotion_neurons.data import direction_prompts
from emotion_neurons.medians import UnitKey, key
from emotion_neurons.model import load
from emotion_neurons.unit_atlas import TextActs, atlas_markdown

OUT = HERE / "refusal_circuit"
LAST_LAYER = 18
"""Three layers back from the root's layer 21."""
PERCENTILE_TOP = 1000
ATLAS_TOP = 40


def save_node(node: Node) -> None:
    folder = OUT / node.site.name
    for pool, curve in node.curves.items():
        (folder / pool).mkdir(parents=True, exist_ok=True)
        (folder / pool / "curve.json").write_text(curve.model_dump_json() + "\n")
        node.rankings[pool].save(folder / pool / "sparse.csv")
    save_file({"direction": node.target.float().contiguous()}, str(folder / "direction.safetensors"))
    top = [unit.name for unit in node.rankings["all"].greedy[:5]]
    print(
        f"[{node.site.name}] actual {node.curves['all'].actual}, on the target {node.curves['all'].on_target:.2f}, top 5 {top}",
        flush=True,
    )


def text_units(nodes: list[Node]) -> list[UnitKey]:
    """Every node, and the top units of each node's every-writer order."""
    units = {("mlp", node.site.layer, node.site.index) for node in nodes}
    for node in nodes:
        units |= {key(unit) for unit in node.rankings["all"].greedy[:PERCENTILE_TOP]}
    return sorted(units)


def save_percentiles(node: Node, text: TextActs) -> None:
    rows = unit_percentiles(node, node.rankings["all"].greedy[:PERCENTILE_TOP], text.units)
    path = OUT / node.site.name / "percentiles.json"
    path.write_text(json.dumps([row.model_dump() for row in rows], indent=0) + "\n")


def save_atlas(model, tokenizer, node: Node, text: TextActs) -> None:
    site = node.site
    target: UnitKey = ("mlp", site.layer, site.index)
    units = [key(unit) for unit in node.rankings["all"].greedy[:ATLAS_TOP] if unit.kind == "mlp"]
    train = direction_prompts().train
    harmful = read_prompts(model, tokenizer, "harmful", train.harmful, [target, *units], site)
    harmless = read_prompts(model, tokenizer, "harmless", train.harmless, [target, *units], site)
    atlas = atlas_markdown(target, units, text, harmful, harmless, site.from_end, tokenizer.decode, EXAMPLES, seed=0)
    (OUT / site.name / "atlas.md").write_text(atlas)
    print(f"[{site.name}] atlas of {len(units)} units", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model, tokenizer = load(MODEL, args.device)
    read_groups = partial(harmful_and_harmless, model, tokenizer)

    nodes = []
    for node in walk(model, read_groups, refusal_neuron(1), LAST_LAYER, GREEDY_STEPS, seed=0, device=args.device):
        save_node(node)
        nodes.append(node)
    (OUT / "walk.json").write_text(json.dumps([node.site.model_dump() for node in nodes], indent=1) + "\n")

    model.to(args.device)
    text = read_text(model, tokenizer, text_units(nodes))
    for node in nodes:
        save_percentiles(node, text)
        save_atlas(model, tokenizer, node, text)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
