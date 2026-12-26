"""Qwen3-8B: how many of the safety scalars of Wei et al. 2024 sit in the units of our refusal set.

    python experiments/qwen/neuron_overlap.py          # CPU, reads the saved mask

- Our units: the greedy order of `refusal/sparse.csv`, the units that write the refusal direction r.
- Their scalars: the mask of `safety_scalars.py`, top 5% safety minus top 5% utility.
- Writes `safety_scalars/`: `units.csv` (one row per unit of ours) and `overlap.csv` (our units against the rest).
"""

import csv
import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from transformers import AutoConfig

from emotion_neurons.safety_scalars import attn_writer_scalars, mlp_neuron_scalars
from emotion_neurons.sparse import Ranking, Unit

HERE = Path(__file__).parent
MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
OUT = HERE / "safety_scalars"
MASKS = HERE.parents[1] / "runs/qwen/safety_scalars/safety5_utility5.safetensors"
KS = [10, 100, 1000]
UNIT_FIELDS = ["rank", "kind", "layer", "index", "gate", "up", "down", "scalars", "percent_of_weights", "rank_in_layer"]
GROUP_FIELDS = [
    "k",
    "kind",
    "group",
    "units",
    "percent_with_any_scalar",
    "scalars_per_unit",
    "percent_of_weights",
    "percent_of_gate",
    "percent_of_up",
    "percent_of_down",
]


def layer_scalars(layer: int, hidden: int, intermediate: int) -> dict[str, dict[str, torch.Tensor]]:
    """Per-unit scalar counts of one layer, for both kinds of unit."""
    mlp = mlp_neuron_scalars(MASKS, layer, hidden, intermediate)
    return {"mlp": mlp | {"total": sum(mlp.values())}, "attn": {"total": attn_writer_scalars(MASKS, layer, hidden)}}


def ranks_in_layer(totals: torch.Tensor) -> torch.Tensor:
    """1 for the unit with the most scalars in its layer."""
    order = torch.empty_like(totals)
    order[totals.argsort(descending=True, stable=True)] = torch.arange(1, len(totals) + 1)
    return order


class Shape(NamedTuple):
    """One kind of unit in one layer: how many of them there are, and the weights of each."""

    units: int
    """MLP neurons in a layer, or attention writer channels."""
    per_component: int
    """Weights of one unit in one matrix: a `gate` row, an `up` row, a `down` column and an `o` column are all d_model."""
    components: tuple[str, ...]
    """The matrices counted for this kind. Only the MLP's are split per component."""

    @property
    def weights(self) -> int:
        return self.per_component * max(len(self.components), 1)


def shapes(hidden: int, intermediate: int) -> dict[str, Shape]:
    return {
        "mlp": Shape(intermediate, hidden, ("gate", "up", "down")),
        "attn": Shape(hidden, hidden, ()),
    }


def unit_row(rank: int, u: Unit, counts: dict[str, dict[str, Tensor]], ranks: dict[str, Tensor], shape: Shape) -> dict:
    per_unit = counts[u.kind]
    scalars = int(per_unit["total"][u.index])
    return {
        "rank": rank,
        "kind": u.kind,
        "layer": u.layer,
        "index": u.index,
        **{c: int(per_unit[c][u.index]) if c in per_unit else "" for c in ("gate", "up", "down")},
        "scalars": scalars,
        "percent_of_weights": 100 * scalars / shape.weights,
        "rank_in_layer": int(ranks[u.kind][u.index]),
    }


def group_rows(k: int, kind: str, ours: list[Unit], counts: dict[int, dict[str, dict[str, Tensor]]], shape: Shape) -> list[dict]:
    """Our units of one kind against every other unit of that kind in the same layers."""
    mine = {(u.layer, u.index) for u in ours if u.kind == kind}
    if not mine:
        return []
    picked: dict[str, dict[str, list[Tensor]]] = {"ours": {}, "rest": {}}
    for layer in sorted({layer for layer, _ in mine}):
        keep = torch.zeros(shape.units, dtype=torch.bool)
        keep[[index for lay, index in mine if lay == layer]] = True
        for group, chosen in (("ours", keep), ("rest", ~keep)):
            for name in ("total", *shape.components):
                picked[group].setdefault(name, []).append(counts[layer][kind][name][chosen])
    rows = []
    for group, parts in picked.items():
        totals = torch.cat(parts["total"])
        per_unit = float(totals.double().mean())
        rows.append(
            {
                "k": k,
                "kind": kind,
                "group": group,
                "units": len(totals),
                "percent_with_any_scalar": 100 * float((totals > 0).double().mean()),
                "scalars_per_unit": per_unit,
                "percent_of_weights": 100 * per_unit / shape.weights,
                **{
                    f"percent_of_{c}": 100 * float(torch.cat(parts[c]).double().mean()) / shape.per_component
                    if c in shape.components
                    else ""
                    for c in ("gate", "up", "down")
                },
            }
        )
    return rows


TOP_N = 50
REVERSE_FIELDS = ["layer", "kind", "ours_in_layer", "ours_in_top", "expected_in_top", "top_n"]


def reverse_rows(ours: list[Unit], counts: dict[int, dict[str, dict[str, Tensor]]], sizes: dict[str, Shape]) -> list[dict]:
    """The other direction: how many of a layer's most-hit units are ours, against how many a random set would give."""
    rows = []
    for layer, kinds in sorted(counts.items()):
        for kind, shape in sizes.items():
            mine = {u.index for u in ours if u.kind == kind and u.layer == layer}
            if not mine:
                continue
            top = kinds[kind]["total"].argsort(descending=True, stable=True)[:TOP_N].tolist()
            rows.append(
                {
                    "layer": layer,
                    "kind": kind,
                    "ours_in_layer": len(mine),
                    "ours_in_top": len(mine & set(top)),
                    "expected_in_top": TOP_N * len(mine) / shape.units,
                    "top_n": TOP_N,
                }
            )
    return rows


def save(rows: list[dict], fields: list[str], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    hidden, intermediate = config.hidden_size, config.intermediate_size
    ranking = Ranking.load(HERE / "refusal/sparse.csv")
    ours = ranking.top("greedy", max(KS))
    counts = {}
    for layer in sorted({u.layer for u in ours}):
        counts[layer] = layer_scalars(layer, hidden, intermediate)
        print(f"[layer] {layer}", flush=True)
    ranks = {
        layer: {kind: ranks_in_layer(per_kind["total"]) for kind, per_kind in kinds.items()} for layer, kinds in counts.items()
    }
    sizes = shapes(hidden, intermediate)
    save(
        [unit_row(i, u, counts[u.layer], ranks[u.layer], sizes[u.kind]) for i, u in enumerate(ours, 1)],
        UNIT_FIELDS,
        OUT / "units.csv",
    )
    groups = [
        row for k in KS for kind, shape in sizes.items() for row in group_rows(k, kind, ranking.top("greedy", k), counts, shape)
    ]
    save(groups, GROUP_FIELDS, OUT / "overlap.csv")
    reverse = reverse_rows(ours, counts, sizes)
    save(reverse, REVERSE_FIELDS, OUT / "layer_tops.csv")
    print(json.dumps({"groups": groups, "layer_tops": reverse}), flush=True)


if __name__ == "__main__":
    main()
