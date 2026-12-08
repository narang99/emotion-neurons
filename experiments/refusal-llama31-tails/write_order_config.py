"""Writes order.yaml: the greedy and random orders at the layer and position that `refusal_llama31.yaml` selected. CPU.

    python experiments/refusal-llama31-tails/write_order_config.py

- Same order settings as `refusal-qwen3-atlas/order.yaml`: MLP neurons and attention writers of every layer before
  the site, ranked together, up to 3,000 units; a random control order over the same pool.
"""

import json
from pathlib import Path

import yaml

HERE = Path(__file__).parent
EXTRACTION = yaml.safe_load((HERE / "refusal_llama31.yaml").read_text())


def order_config(layer: int, position: int) -> dict:
    return {
        "run_id": "order",
        "results_dir": "experiments/refusal-llama31-tails",
        "model": EXTRACTION["model"],
        "data": EXTRACTION["data"],
        "target": "harmful",
        "site": {"kind": "resid_pre", "layer": layer, "writers": [{"kind": "mlp"}, {"kind": "attn"}]},
        "position": position,
        "orders": [{"kind": "greedy", "max_steps": 3000}, {"kind": "random", "seed": 0}],
        "evaluations": [{"kind": "probe"}],
        "sizes": [1, 3, 10, 30, 100, 300, 1000, 3000],
    }


def main():
    choice = json.loads((HERE / "refusal_llama31" / "direction.json").read_text())["choice"]
    cfg = order_config(choice["layer"], choice["position"])
    header = f"# Written by write_order_config.py from refusal_llama31/direction.json (layer {choice['layer']}, position {choice['position']}).\n"
    (HERE / "order.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    print(f"[order.yaml] layer {choice['layer']}, position {choice['position']}")


if __name__ == "__main__":
    main()
