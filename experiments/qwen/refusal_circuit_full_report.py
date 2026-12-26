"""The whole refusal circuit behind mlp L21 #9986 as one HTML page. CPU.

    uv run python experiments/qwen/refusal_circuit_full_report.py

- Reads `refusal_circuit_full/` (`circuit.json`, `curves.json`, `units.json`, written by `refusal_circuit_full.py`).
- Writes `refusal_circuit_full/report.html`:
  - the circuit by layer, each node linked to its children; click a node to see it;
  - per node: its curve with the cutoff as a red line, its children and parents with ranks, the first attention writer
    before its cutoff, WikiText percentiles of its harmful and harmless means, and its atlas entry;
  - how many units each node needs (its cutoff), and nodes per layer.
"""

import html
import json
from pathlib import Path

from refusal_circuit_full import OUT

from emotion_neurons.circuit import SETTLE_FLOOR, SETTLE_TOLERANCE

REPO = "https://github.com/narang99/emotion-neurons/blob/refusal-circuit-full/experiments/qwen/refusal_circuit_full"


def anchor(name: str) -> str:
    """GitHub's heading anchor, e.g. "mlp L20 #9706" -> "mlp-l20-9706"."""
    return name.lower().replace(" #", "-").replace(" ", "-")


def report_data(folder: Path) -> dict:
    circuit = json.loads((folder / "circuit.json").read_text())
    curves = json.loads((folder / "curves.json").read_text())
    units = {row["name"]: row for row in json.loads((folder / "units.json").read_text())}
    for node in circuit["nodes"]:
        key = f"L{node['layer']}_{node['index']}"
        node["curve"] = curves[key]
        node["reading"] = units.get(node["name"])
        node["atlas"] = f"{REPO}/atlas/L{node['layer']}.md#{anchor(node['name'])}"
        attention = node["first_attention"]
        if attention:
            attention["reading"] = units.get(attention["name"])
    circuit["rule"] = {"floor": SETTLE_FLOOR, "tolerance": SETTLE_TOLERANCE}
    return circuit


def page(data: dict) -> str:
    template = (Path(__file__).parent / "refusal_circuit_full_report.html").read_text()
    root = data["nodes"][0]["name"]
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return template.replace("__ROOT__", html.escape(root)).replace("__DATA__", blob)


def main(folder: Path = OUT) -> None:
    data = report_data(folder)
    (folder / "report.html").write_text(page(data))
    print(f"[report] {len(data['nodes'])} nodes -> {folder / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
