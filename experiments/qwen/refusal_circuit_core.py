"""Qwen3-8B: layers 15 to 21 of the whole refusal circuit, with every per-node reading. GPU.

    uv run python experiments/qwen/refusal_circuit_core.py --step trace   # three pools per node; resumes from --runs
    uv run python experiments/qwen/refusal_circuit_core.py --step text    # WikiText readings, after trace

- Nodes: the neurons of `refusal_circuit_full/circuit.json` in layers 15 to 21.
- trace: each node traced with the pools all, mlp and attn (`circuit.trace_node`).
  - A node whose three `curve.json` files are in `--runs` is loaded, not traced.
  - Writes `nodes.json`: per node, the curve of each pool at log-spaced k, each pool's cutoff, the top 100 units of the
    every-writer order with the change each makes to the curve, attention counts, and the first attention writer
    before the cutoff.
- text: one WikiText-2 pass (800 chunks of 256 tokens, as for the atlas).
  - `percentiles/<node>.json`: the top 1000 units of each node's every-writer order, their means as WikiText percentiles.
  - `cosines/L<layer>.json`: per layer, the cosine of every token's resid_mid with the layer's harmful - harmless
    direction, its elbow (`direction_tokens.elbow`) against a random direction's, and the tokens above the elbow.
  - `atlas.json`: `unit_atlas.unit_entry` for every node.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
from neuron_input import GREEDY_STEPS, HERE, PROMPT_BATCH, TEXT_BATCH, TEXT_CHUNKS, refusal_neuron
from refusal import MODEL
from unit_atlas import EXAMPLES, read_prompts, read_text

from emotion_neurons.circuit import POOLS, Node, free_gpu, settled_at, trace_node, unit_percentiles
from emotion_neurons.data import direction_prompts, sample, wikitext_chunks
from emotion_neurons.direction_tokens import elbow, log_spaced_curve, random_direction, text_cosines
from emotion_neurons.full_circuit import LayerMeans, layer_means
from emotion_neurons.medians import UnitKey, key
from emotion_neurons.model import load, prompt_rows
from emotion_neurons.neuron_input import Curve, NeuronRead, NeuronSite, Weights
from emotion_neurons.sparse import KINDS, Ranking, writer_weights
from emotion_neurons.unit_atlas import context, read_unit, unit_entry

FULL = HERE / "refusal_circuit_full"
OUT = HERE / "refusal_circuit_core"
RUNS = Path("runs/qwen/refusal_circuit_core")
LAYERS = range(15, 22)
CURVE_POINTS = 100
TOP_UNITS = 100
PERCENTILE_TOP = 1000
ELBOW_TOKENS_MAX = 500
"""Contexts kept above the elbow at most, so a late elbow does not write thousands."""


def write_atomically(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sites_in_scope() -> list[NeuronSite]:
    from_end = refusal_neuron(1).from_end
    nodes = json.loads((FULL / "circuit.json").read_text())["nodes"]
    return [NeuronSite(layer=n["layer"], index=n["index"], from_end=from_end) for n in nodes if n["layer"] in LAYERS]


def node_folder(runs: Path, site: NeuronSite) -> Path:
    return runs / "nodes" / site.name


def load_node(runs: Path, site: NeuronSite, high, low) -> Node | None:
    folder = node_folder(runs, site)
    if not all((folder / pool / "curve.json").exists() for pool in POOLS):
        return None
    curves = {pool: Curve.model_validate_json((folder / pool / "curve.json").read_text()) for pool in POOLS}
    rankings = {pool: Ranking.load(folder / pool / "sparse.csv") for pool in POOLS}
    return Node(site, high, low, curves, rankings, high.resid_mid - low.resid_mid)


def save_node(runs: Path, node: Node) -> None:
    for pool in POOLS:
        folder = node_folder(runs, node.site) / pool
        folder.mkdir(parents=True, exist_ok=True)
        node.rankings[pool].save(folder / "sparse.csv.tmp")
        os.replace(folder / "sparse.csv.tmp", folder / "sparse.csv")
        write_atomically(folder / "curve.json", node.curves[pool].model_dump_json() + "\n")  # last: marks the pool done


def log_spaced(n: int) -> list[int]:
    return sorted({max(1, round(math.exp(math.log(n) * i / (CURVE_POINTS - 1)))) for i in range(CURVE_POINTS)})


def at_ranks(values: list[float]) -> dict:
    ks = log_spaced(len(values))
    return {"k": ks, "values": [round(values[k - 1], 4) for k in ks]}


def node_record(node: Node) -> dict:
    curve, order = node.curves["all"], node.rankings["all"].greedy
    cutoffs = {pool: settled_at(node.curves[pool].top, node.curves[pool].on_target) for pool in POOLS}
    ranked = order if cutoffs["all"] is None else order[: cutoffs["all"]]
    attention = next(((rank, u) for rank, u in enumerate(ranked, 1) if u.kind == "attn"), None)
    steps = [curve.top[0], *(b - a for a, b in zip(curve.top, curve.top[1:]))]
    return {
        "name": f"mlp L{node.site.layer} #{node.site.index}",
        "key": node.site.name,
        "layer": node.site.layer,
        "index": node.site.index,
        "actual": curve.actual,
        "on_target": curve.on_target,
        "cutoffs": cutoffs,
        "curves": {pool: at_ranks(node.curves[pool].top) for pool in POOLS},
        "random": at_ranks(curve.random),
        "top_units": [
            {
                "rank": rank,
                "name": u.name,
                "kind": u.kind,
                "layer": u.layer,
                "index": u.index,
                "shift": u.shift,
                "step": steps[rank - 1],
            }
            for rank, u in enumerate(order[:TOP_UNITS], 1)
        ],
        "attention_in_top": {k: sum(u.kind == "attn" for u in order[:k]) for k in (10, 100, 1000)},
        "attention_before_cutoff": sum(u.kind == "attn" for u in ranked),
        "first_attention": None if attention is None else {"rank": attention[0], "name": attention[1].name},
    }


def trace_all(model, harmful: LayerMeans, harmless: LayerMeans, runs: Path, device: str) -> list[Node]:
    root = refusal_neuron(1)
    write = {kind: writer_weights(model, kind, root.layer + 1) for kind in KINDS}
    nodes = []
    for i, site in enumerate(sites_in_scope(), 1):
        high, low = harmful.at(site), harmless.at(site)
        node = load_node(runs, site, high, low)
        if node is None:
            weights = Weights(NeuronRead.of(model, site), write)
            node = trace_node(weights, high, low, site, GREEDY_STEPS, seed=0, device=device)
            save_node(runs, node)
            free_gpu()
            print(f"[node {i}] {site.name} traced", flush=True)
        else:
            print(f"[node {i}] {site.name} loaded", flush=True)
        nodes.append(node)
    return nodes


def save_percentiles(out: Path, nodes: list[Node], text) -> None:
    for node in nodes:
        rows = unit_percentiles(node, node.rankings["all"].greedy[:PERCENTILE_TOP], text.units)
        compact = [[r.rank, r.kind, r.layer, r.index, round(r.high_percentile, 3), round(r.low_percentile, 3)] for r in rows]
        write_atomically(out / "percentiles" / f"{node.site.name}.json", json.dumps(compact, separators=(",", ":")) + "\n")


def save_cosines(out: Path, model, tokenizer, harmful: LayerMeans, harmless: LayerMeans, text) -> None:
    rows = sample(wikitext_chunks(tokenizer), TEXT_CHUNKS, seed=0)
    directions = {layer: harmful.resid_mid[layer] - harmless.resid_mid[layer] for layer in LAYERS}
    controls = {layer: random_direction(directions[layer].numel(), seed=layer) for layer in LAYERS}
    real = text_cosines(model, directions, rows, tokenizer.pad_token_id, TEXT_BATCH)
    control = text_cosines(model, controls, rows, tokenizer.pad_token_id, TEXT_BATCH)
    for layer in LAYERS:
        found, against = elbow(real[layer]), elbow(control[layer])
        order = real[layer].argsort(descending=True)[: min(max(found.rank, 50), ELBOW_TOKENS_MAX)]
        record = {
            "layer": layer,
            "tokens": len(real[layer]),
            "elbow": found.model_dump(),
            "control_elbow": against.model_dump(),
            "curve": log_spaced_curve(real[layer], CURVE_POINTS),
            "control_curve": log_spaced_curve(control[layer], CURVE_POINTS),
            "top": [{"cosine": float(real[layer][t]), "text": context(text, int(t), tokenizer.decode)} for t in order],
        }
        write_atomically(out / "cosines" / f"L{layer}.json", json.dumps(record) + "\n")
        print(
            f"[cosines] L{layer} elbow {found.rank} (cos {found.cosine:.3f}, depth {found.depth:.3f}), control depth {against.depth:.3f}",
            flush=True,
        )


def save_atlas(out: Path, model, tokenizer, nodes: list[Node], text) -> None:
    train, root = direction_prompts().train, refusal_neuron(1)
    units: list[UnitKey] = [("mlp", n.site.layer, n.site.index) for n in nodes]
    harmful = read_prompts(model, tokenizer, "harmful", train.harmful, units, root)
    harmless = read_prompts(model, tokenizer, "harmless", train.harmless, units, root)
    entries = {
        f"L{u[1]}_{u[2]}": unit_entry(
            u, read_unit(u, text, harmful, harmless), text, harmful, harmless, tokenizer.decode, EXAMPLES, seed=0
        )
        for u in units
    }
    write_atomically(out / "atlas.json", json.dumps(entries) + "\n")
    print(f"[atlas] {len(entries)} entries", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["trace", "text"], required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--runs", type=Path, default=RUNS)
    args = parser.parse_args()
    root = refusal_neuron(1)

    model, tokenizer = load(MODEL, args.device)
    train, pad = direction_prompts().train, tokenizer.pad_token_id
    harmful = layer_means(model, "harmful", prompt_rows(tokenizer, train.harmful), pad, root, PROMPT_BATCH)
    harmless = layer_means(model, "harmless", prompt_rows(tokenizer, train.harmless), pad, root, PROMPT_BATCH)
    model.to("cpu")
    free_gpu()
    nodes = trace_all(model, harmful, harmless, args.runs, args.device)
    write_atomically(args.out / "nodes.json", json.dumps([node_record(n) for n in nodes]) + "\n")
    print(f"[trace] {len(nodes)} nodes", flush=True)
    if args.step == "trace":
        print("[done]", flush=True)
        return

    model.to(args.device)
    units = sorted(
        {key(u) for n in nodes for u in n.rankings["all"].greedy[:PERCENTILE_TOP]}
        | {("mlp", n.site.layer, n.site.index) for n in nodes}
    )
    text = read_text(model, tokenizer, units)
    save_percentiles(args.out, nodes, text)
    save_cosines(args.out, model, tokenizer, harmful, harmless, text)
    save_atlas(args.out, model, tokenizer, nodes, text)
    print("[done]", flush=True)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
