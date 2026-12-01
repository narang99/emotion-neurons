"""Step 4: the atlas labels of the top-k units of the greedy order. CPU.

    python experiments/refusal-qwen3-atlas/labels.py --k 100

- Atlas: `stdlogits/neuron-lens` (CC-BY-4.0), Qwen3-8B, one record per pole (layer, neuron, pole +1 / -1), downloaded
  to runs/qwen3-atlas/labels/ by `atlas-categories-qwen3`. Claude Haiku wrote `fires` (what the pole reads) and
  `writes` (what it adds), from the pole's activations over 15.4M tokens of general text.
- Pole of a neuron here: the sign of its Δā (parts.safetensors). Harmful prompts push the neuron that way.
- Gain: the share of |r|² the greedy order added when it picked the unit (orders.safetensors, `greedy/rebuilt`).
- Attention writers have no atlas records. They are listed with their layer, head and dimension only.
- Writes units.json and units.md (the table, in greedy order).
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file

from emotion_neurons.pool import stored_blocks, unit_name

HERE = Path(__file__).parent
ATLAS = Path("runs/qwen3-atlas/labels")
HEAD_DIM = 128


def step_gains(rebuilt: torch.Tensor) -> torch.Tensor:
    return torch.diff(rebuilt, prepend=rebuilt.new_zeros(1))


def atlas_pole(layer: int, neuron: int, pole: int) -> dict:
    df = pd.read_parquet(ATLAS / f"L{layer:02d}.parquet", filters=[("neuron", "==", neuron), ("pole", "==", pole)])
    if df.empty:
        return {"fires": None, "fires_conf": None, "writes": None, "writes_conf": None, "note": None}
    row = df.iloc[0]
    return {
        k: (float(row[k]) if k.endswith("conf") else row[k]) for k in ("fires", "fires_conf", "writes", "writes_conf", "note")
    }


def unit_record(rank: int, index: int, blocks, shift: float, gain: float) -> dict:
    name = unit_name(index, blocks)
    record = {"rank": rank, "gain": gain, "delta_a": shift} | name
    if name["writer"] == "attn":
        return record | {"head": name["neuron"] // HEAD_DIM, "dim": name["neuron"] % HEAD_DIM}
    pole = 1 if shift > 0 else -1
    return record | {"pole": pole} | atlas_pole(name["layer"], name["neuron"], pole)


def cell(text) -> str:
    return "" if text is None else str(text).replace("|", "/").replace("\n", " ")


def markdown(records: list[dict]) -> str:
    lines = [
        "| rank | unit | pole | Δā | gain | fires (conf) | writes (conf) | note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        if r["writer"] == "attn":
            unit = f"L{r['layer']} attn head {r['head']} dim {r['dim']}"
            lines.append(f"| {r['rank']} | {unit} |  | {r['delta_a']:+.3f} | {r['gain']:.4f} | no atlas record |  |  |")
            continue
        unit = f"L{r['layer']} n{r['neuron']}"
        pole = "high" if r["pole"] > 0 else "low"
        fires = f"{cell(r['fires'])} ({r['fires_conf']:.2f})" if r["fires"] else "missing"
        writes = f"{cell(r['writes'])} ({r['writes_conf']:.2f})" if r["writes"] else ""
        lines.append(
            f"| {r['rank']} | {unit} | {pole} | {r['delta_a']:+.3f} | {r['gain']:.4f} | {fires} | {writes} | {cell(r['note'])} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, required=True)
    k = parser.parse_args().k
    orders = load_file(str(HERE / "order" / "orders.safetensors"))
    blocks = stored_blocks(orders)
    order, gains = orders["greedy/order"][:k], step_gains(orders["greedy/rebuilt"])[:k]
    shift = load_file(str(HERE / "parts.safetensors"))["shift"]
    records = [unit_record(i, int(u), blocks, float(shift[u]), float(g)) for i, (u, g) in enumerate(zip(order, gains))]
    (HERE / "units.json").write_text(json.dumps(records, indent=1))
    (HERE / "units.md").write_text(markdown(records))
    print(f"[saved] units.json, units.md: {k} units, {sum(r['writer'] == 'mlp' for r in records)} MLP")


if __name__ == "__main__":
    main()
