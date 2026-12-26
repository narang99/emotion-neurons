"""Builds `refusal_circuit_core/site/data.json`, for the circuit core's graph and node pages. CPU.

    uv run python experiments/qwen/refusal_circuit_core_site.py
    python -m http.server -d experiments/qwen/refusal_circuit_core/site 8765

- Nodes: the 47 neurons of layers 15 to 21, from `refusal_circuit_core/nodes.json`.
- Edges: each node's children in the whole circuit (`refusal_circuit_full/circuit.json`).
  - Weight: the change the child makes to the node's curve when the greedy search adds it.
    Example: a curve of -3.1 at k = 1 and -5.0 at k = 2 gives the rank-2 unit a weight of -1.9.
  - Children below layer 15 are kept as inputs from outside the core.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
CORE = HERE / "refusal_circuit_core"
FULL = HERE / "refusal_circuit_full"
SITE = CORE / "site"
LOWEST = 15
BINS = [0.1, 1, 5, 25, 75, 95, 99, 99.9]
"""Percentile bin edges: below p0.1, p0.1 to p1, ..., above p99.9."""


def read_json(path: Path):
    return json.loads(path.read_text())


def bin_of(percentile: float) -> int:
    return sum(percentile >= edge for edge in BINS)


def histograms(rows: list[list]) -> dict:
    """Per top-k and kind, how many units' harmful means fall in each percentile bin."""
    out = {}
    for k in (10, 100, 1000):
        counts = {"mlp": [0] * (len(BINS) + 1), "attn": [0] * (len(BINS) + 1)}
        for _rank, kind, _layer, _index, high, _low in rows[:k]:
            counts[kind][bin_of(high)] += 1
        out[k] = counts
    return out


def edges(node: dict, children: list[dict]) -> list[dict]:
    steps = {u["rank"]: u["step"] for u in node["top_units"]}
    return [{"child": c["name"], "rank": c["rank"], "weight": steps[c["rank"]], "shift": c["shift"]} for c in children]


def unit_percentile(rows: list[list], rank: int) -> dict:
    _rank, kind, layer, index, high, low = rows[rank - 1]
    return {"high_percentile": high, "low_percentile": low}


def build() -> dict:
    nodes = read_json(CORE / "nodes.json")
    circuit = {n["name"]: n for n in read_json(FULL / "circuit.json")["nodes"]}
    atlas = read_json(CORE / "atlas.json")
    out_nodes = []
    for node in nodes:
        rows = read_json(CORE / "percentiles" / f"{node['key']}.json")
        first = node["first_attention"]
        out_nodes.append(
            {
                **node,
                "edges": edges(node, circuit[node["name"]]["children"]),
                "histograms": histograms(rows),
                "percentiles": {r[0]: {"high": r[4], "low": r[5]} for r in rows[:100]},
                "first_attention": None if first is None else {**first, **unit_percentile(rows, first["rank"])},
                "atlas": atlas[node["key"]],
            }
        )
    layers = sorted({n["layer"] for n in nodes})
    cosines = {layer: read_json(CORE / "cosines" / f"L{layer}.json") for layer in layers}
    return {"lowest": LOWEST, "bins": BINS, "nodes": out_nodes, "cosines": cosines}


def main() -> None:
    data = build()
    (SITE / "data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"{len(data['nodes'])} nodes, {sum(len(n['edges']) for n in data['nodes'])} edges -> {SITE / 'data.json'}")


if __name__ == "__main__":
    main()
