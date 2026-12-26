"""The refusal-circuit walk as one HTML page. CPU.

    uv run python experiments/qwen/refusal_circuit_report.py

- Reads `refusal_circuit/` (written by `refusal_circuit.py`) and writes `refusal_circuit/report.html`.
- Per node:
  - the activation graph: the node on the summed write of the top k units, for the pools all, mlp and attn,
    and for a random order; dotted, its activation on the whole input; dashed, its real harmful and harmless means;
  - k needed: the first k from which the curve stays at 90% or more of the whole-input activation;
  - attention writers in the top 10, 100 and 1000, and those ranked above the next node;
  - where the top 10, 100 and 1000 units sit in their own WikiText distribution, MLP and attention apart;
  - links to the node's atlas entry (in its parent's atlas) and to its own atlas.
"""

import csv
import html
import json
from pathlib import Path

from refusal_circuit import OUT

REPO = "https://github.com/narang99/emotion-neurons/blob/refusal-circuit/experiments/qwen/refusal_circuit"
POOLS = ("all", "mlp", "attn")
REACHED = 0.9
TOPS = (10, 100, 1000)
BINS = [0, 0.1, 1, 5, 25, 75, 95, 99, 99.9, 100.0001]
"""Percentile bins: the tails get narrow bins, because the units that matter sit there."""


def first_k_staying_above(curve: list[float], target: float, share: float) -> int | None:
    """The first k from which the curve stays at `share` of the target or past it, on the target's side.

    Example: target -10, curve [-2, -9.5, -8, -9.1, -12]: k = 4, because -8 at k = 3 is short of -9.
    """
    k = None
    for i, value in enumerate(curve, 1):
        if value / target >= share:
            k = k or i
        else:
            k = None
    return k


def greedy_units(path: Path) -> list[dict]:
    with path.open() as f:
        return [row for row in csv.DictReader(f) if row["order"] == "greedy"]


def unit_name(row: dict) -> str:
    return f"{row['kind']} L{row['layer']} #{row['index']}"


def anchor(name: str) -> str:
    """GitHub's heading anchor, e.g. "mlp L20 #9706" -> "mlp-l20-9706"."""
    return name.lower().replace(" #", "-").replace(" ", "-")


def histogram(rows: list[dict], kind: str) -> list[int]:
    counts = [0] * (len(BINS) - 1)
    for row in rows:
        if row["kind"] != kind:
            continue
        p = row["high_percentile"]
        counts[next(i for i in range(len(counts)) if BINS[i] <= p < BINS[i + 1])] += 1
    return counts


def node_data(site: dict, parent: str | None) -> dict:
    name = f"L{site['layer']}_{site['index']}"
    folder = OUT / name
    curves = {pool: json.loads((folder / pool / "curve.json").read_text()) for pool in POOLS}
    order = greedy_units(folder / "all" / "sparse.csv")
    on_target = curves["all"]["on_target"]
    percentiles = json.loads((folder / "percentiles.json").read_text())
    first_mlp = next(i for i, row in enumerate(order) if row["kind"] == "mlp")
    label = f"mlp L{site['layer']} #{site['index']}"
    entry = f"{REPO}/{parent}/atlas.md#{anchor(label)}" if parent else f"{REPO}/{name}/atlas.md#the-target-neuron-and-its-units"
    return {
        "name": label,
        "actual": curves["all"]["actual"],
        "on_target": on_target,
        "curves": {pool: [round(v, 4) for v in curves[pool]["top"]] for pool in POOLS},
        "random": [round(v, 4) for v in curves["all"]["random"]],
        "k_needed": {pool: first_k_staying_above(curves[pool]["top"], on_target, REACHED) for pool in POOLS},
        "attn_in_top": {k: sum(row["kind"] == "attn" for row in order[:k]) for k in TOPS},
        "top5": [unit_name(row) for row in order[:5]],
        "next": unit_name(order[first_mlp]),
        "attn_above_next": [unit_name(row) for row in order[:first_mlp]],
        "hist": {k: {kind: histogram(percentiles[:k], kind) for kind in ("mlp", "attn")} for k in TOPS},
        "atlas_entry": entry,
        "atlas_own": f"{REPO}/{name}/atlas.md",
    }


def report_data() -> list[dict]:
    sites = json.loads((OUT / "walk.json").read_text())
    nodes, parent = [], None
    for site in sites:
        nodes.append(node_data(site, parent))
        parent = f"L{site['layer']}_{site['index']}"
    return nodes


def page(nodes: list[dict]) -> str:
    template = (Path(__file__).parent / "refusal_circuit_report.html").read_text()
    data = json.dumps({"nodes": nodes, "bins": BINS, "reached": REACHED}, separators=(",", ":"))
    chain = " → ".join(html.escape(node["name"]) for node in nodes)
    return template.replace("__CHAIN__", chain).replace("__DATA__", data.replace("</", "<\\/"))


def main() -> None:
    nodes = report_data()
    (OUT / "report.html").write_text(page(nodes))
    print(f"[report] {len(nodes)} nodes -> {OUT / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
