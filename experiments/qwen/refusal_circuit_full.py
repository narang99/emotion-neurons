"""Qwen3-8B: the whole circuit behind the top refusal neuron, traced depth first (`emotion_neurons.full_circuit`). GPU.

    uv run python experiments/qwen/refusal_circuit_full.py                       # the full run
    uv run python experiments/qwen/refusal_circuit_full.py --max-nodes 5 \\
        --out /tmp/smoke --runs /tmp/smoke_runs                                  # a smoke test, post-pass included

- Root: mlp L21 #9986. Groups: r's 128 harmful and 128 harmless train prompts, at r's token.
- Children: the MLP neurons before a node's cutoff, at most `MAX_CHILDREN`.
- Resumes: a node whose `curve.json` is in `--runs` is loaded, not traced. Rerun the same command after a crash.
- `--step` (for `scripts/launch_hf_job.sh`, which uploads the outputs after each step): a node cap for this run.
  - Steps "500 1000 2000 final" trace up to 500 nodes, upload, go on to 1000 from the saved nodes, and so on.
  - `final` uses `MAX_NODES`. The post-pass (percentiles, atlas) runs when the walk has ended before its cap,
    and always on `final` or without `--step`.
- Writes, in `--runs` (large, not committed): `nodes/L<layer>_<index>/sparse.csv` and `curve.json`.
- Writes, in `--out` (committed):
  - `circuit.json`: every node with its cutoff, children and first attention writer before the cutoff;
    rewritten every `SNAPSHOT_EVERY` nodes during the walk;
  - `curves.json`: each node's curve at log-spaced k, for the report;
  - `units.json`: harmful and harmless means of every node, and of each first attention writer, as WikiText percentiles;
  - `atlas/L<layer>.md`: `unit_atlas` sections for the circuit's neurons in that layer.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from neuron_input import GREEDY_STEPS, HERE, PROMPT_BATCH, refusal_neuron
from refusal import MODEL
from unit_atlas import EXAMPLES, read_prompts, read_text

from emotion_neurons.circuit import free_gpu
from emotion_neurons.data import direction_prompts
from emotion_neurons.full_circuit import LayerMeans, Traced, depth_first, layer_means
from emotion_neurons.medians import UnitKey
from emotion_neurons.model import load, prompt_rows
from emotion_neurons.neuron_input import Curve, NeuronRead, NeuronSite, Weights, trace
from emotion_neurons.percentiles import percentile
from emotion_neurons.sparse import KINDS, Ranking, Unit, writer_weights
from emotion_neurons.unit_atlas import overview_table, read_unit, unit_section

OUT = HERE / "refusal_circuit_full"
RUNS = Path("runs/qwen/refusal_circuit_full")
MAX_CHILDREN = 20
MAX_NODES = 5000
SNAPSHOT_EVERY = 20
CURVE_POINTS = 100


def write_atomically(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class Tracer:
    """Traces one node with every writer in the pool, or loads it from an earlier run."""

    def __init__(self, model, harmful: LayerMeans, harmless: LayerMeans, write, runs: Path, device: str):
        self.model, self.harmful, self.harmless, self.write, self.runs, self.device = (
            model,
            harmful,
            harmless,
            write,
            runs,
            device,
        )
        self.loaded = 0

    def folder(self, site: NeuronSite) -> Path:
        return self.runs / "nodes" / site.name

    def __call__(self, site: NeuronSite) -> tuple[Curve, Ranking]:
        folder = self.folder(site)
        if (folder / "curve.json").exists():
            self.loaded += 1
            return Curve.model_validate_json((folder / "curve.json").read_text()), Ranking.load(folder / "sparse.csv")
        weights = Weights(NeuronRead.of(self.model, site), self.write)
        high, low = self.harmful.at(site), self.harmless.at(site)
        curve, ranking, _ = trace(weights, high, low, site, steps=GREEDY_STEPS, seed=0, device=self.device)
        free_gpu()
        folder.mkdir(parents=True, exist_ok=True)
        ranking.save(folder / "sparse.csv.tmp")
        os.replace(folder / "sparse.csv.tmp", folder / "sparse.csv")
        write_atomically(folder / "curve.json", curve.model_dump_json() + "\n")  # last: marks the node done
        return curve, ranking


def first_attention(t: Traced) -> dict | None:
    ranked = t.ranking.greedy if t.cutoff is None else t.ranking.greedy[: t.cutoff]
    rank, unit = next(((r, u) for r, u in enumerate(ranked, 1) if u.kind == "attn"), (None, None))
    return (
        None if unit is None else {"name": unit.name, "layer": unit.layer, "index": unit.index, "rank": rank, "shift": unit.shift}
    )


def node_record(order: int, t: Traced) -> dict:
    ranked = t.ranking.greedy if t.cutoff is None else t.ranking.greedy[: t.cutoff]
    return {
        "order": order,
        "name": f"mlp L{t.site.layer} #{t.site.index}",
        "layer": t.site.layer,
        "index": t.site.index,
        "cutoff": t.cutoff,
        "on_target": t.curve.on_target,
        "actual": t.curve.actual,
        "children": [{"name": c.unit.name, "rank": c.rank, "shift": c.unit.shift} for c in t.children],
        "attention_before_cutoff": sum(u.kind == "attn" for u in ranked),
        "first_attention": first_attention(t),
    }


def log_spaced(n: int, points: int) -> list[int]:
    return sorted({max(1, round(math.exp(math.log(n) * i / (points - 1)))) for i in range(points)})


def curves_record(nodes: list[Traced]) -> dict:
    out = {}
    for t in nodes:
        ks = log_spaced(len(t.curve.top), CURVE_POINTS)
        out[t.site.name] = {
            "k": ks,
            "top": [round(t.curve.top[k - 1], 4) for k in ks],
            "random": [round(t.curve.random[k - 1], 4) for k in ks if k <= len(t.curve.random)],
        }
    return out


def save_circuit(out: Path, nodes: list[Traced], root: NeuronSite, done: bool) -> None:
    record = {
        "root": root.model_dump(),
        "max_children": MAX_CHILDREN,
        "complete": done,
        "nodes": [node_record(i, t) for i, t in enumerate(nodes)],
    }
    write_atomically(out / "circuit.json", json.dumps(record, indent=0) + "\n")


def text_units(nodes: list[Traced]) -> list[UnitKey]:
    units = {("mlp", t.site.layer, t.site.index) for t in nodes}
    units |= {("attn", a["layer"], a["index"]) for t in nodes if (a := first_attention(t))}
    return sorted(units)


def save_units(out: Path, units: list[UnitKey], text, harmful: LayerMeans, harmless: LayerMeans) -> None:
    rows = []
    for kind, layer, index in units:
        high, low = float(harmful.acts[kind][layer, index]), float(harmless.acts[kind][layer, index])
        values = text.units[kind, layer, index]
        rows.append(
            {
                "name": f"{kind} L{layer} #{index}",
                "high_mean": high,
                "high_percentile": percentile(values, high),
                "low_mean": low,
                "low_percentile": percentile(values, low),
            }
        )
    write_atomically(out / "units.json", json.dumps(rows, indent=0) + "\n")


def save_atlas(out: Path, model, tokenizer, nodes: list[Traced], text, top: NeuronSite) -> None:
    """One file per layer, with an overview table and a section per circuit neuron of that layer."""
    train = direction_prompts().train
    units = sorted({("mlp", t.site.layer, t.site.index) for t in nodes})
    harmful = read_prompts(model, tokenizer, "harmful", train.harmful, units, top)
    harmless = read_prompts(model, tokenizer, "harmless", train.harmless, units, top)
    (out / "atlas").mkdir(exist_ok=True)
    for layer in sorted({unit[1] for unit in units}):
        in_layer = [unit for unit in units if unit[1] == layer]
        readings = [read_unit(unit, text, harmful, harmless) for unit in in_layer]
        lines = [
            f"# Atlas: the circuit's MLP neurons in layer {layer}",
            "",
            f"- Prompts: {len(harmful.prompts)} harmful, {len(harmless.prompts)} harmless, read at token {top.from_end} from the end.",
            "- Percentile: the share of WikiText tokens below the value. Text examples: the token in [[ ]].",
            "",
            *overview_table(readings),
        ]
        for unit, reading in zip(in_layer, readings, strict=True):
            lines += unit_section(unit, reading, text, harmful, harmless, tokenizer.decode, EXAMPLES, seed=0)
        write_atomically(out / "atlas" / f"L{layer}.md", "\n".join(lines) + "\n")
    print(f"[atlas] {len(units)} neurons in {len({u[1] for u in units})} layers", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-nodes", type=int, default=MAX_NODES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--step", help="a node cap for this run, e.g. 500, or 'final'")
    args = parser.parse_args()
    max_nodes = int(args.step) if args.step not in (None, "final") else args.max_nodes
    args.out.mkdir(parents=True, exist_ok=True)
    root = refusal_neuron(1)

    model, tokenizer = load(MODEL, args.device)
    train = direction_prompts().train
    pad = tokenizer.pad_token_id
    harmful = layer_means(model, "harmful", prompt_rows(tokenizer, train.harmful), pad, root, PROMPT_BATCH)
    harmless = layer_means(model, "harmless", prompt_rows(tokenizer, train.harmless), pad, root, PROMPT_BATCH)
    model.to("cpu")
    free_gpu()
    write = {kind: writer_weights(model, kind, root.layer + 1) for kind in KINDS}
    print(f"[means] {harmful.n} harmful, {harmless.n} harmless, layers 0 to {root.layer}", flush=True)

    tracer = Tracer(model, harmful, harmless, write, args.runs, args.device)
    nodes: list[Traced] = []
    start = time.time()
    for t in depth_first(root, tracer, MAX_CHILDREN, max_nodes):
        nodes.append(t)
        print(
            f"[node {len(nodes)}] {t.site.name} cutoff {t.cutoff} children {len(t.children)} "
            f"loaded {tracer.loaded} elapsed {time.time() - start:.0f}s",
            flush=True,
        )
        if len(nodes) % SNAPSHOT_EVERY == 0:
            save_circuit(args.out, nodes, root, done=False)
    complete = len(nodes) < max_nodes
    save_circuit(args.out, nodes, root, done=complete)
    write_atomically(args.out / "curves.json", json.dumps(curves_record(nodes), separators=(",", ":")) + "\n")
    print(f"[walk] {len(nodes)} nodes, {tracer.loaded} loaded, {time.time() - start:.0f}s, complete {complete}", flush=True)
    if not (complete or args.step in (None, "final")):
        print("[done] walk capped, post-pass left for a later step", flush=True)
        return

    del write
    model.to(args.device)
    units = text_units(nodes)
    text = read_text(model, tokenizer, units)
    save_units(args.out, units, text, harmful, harmless)
    save_atlas(args.out, model, tokenizer, nodes, text, root)
    print("[done]", flush=True)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
