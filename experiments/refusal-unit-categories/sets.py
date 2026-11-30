"""Which neurons build each category direction, and at which k. Shared by the GPU and CPU scripts.

- A category's neurons: the ones the reviewer accepted in it (categories.json), in merged MLP rank order, so k = 1 is
  the category's most important neuron for refusal.
- Sets: the three categories with enough neurons (fraud_theft 35, violence_weapons 17, hate_harassment 12), and
  general_harm (131) as the shared part.
- Control: a random order of all 381 pole neurons (seed 0). Its first k neurons are refusal neurons of any category,
  so it tells whether category membership matters beyond being a refusal neuron.
"""

import json
import random
from pathlib import Path

HERE = Path(__file__).parent
CATEGORY_SETS = ["fraud_theft", "violence_weapons", "hate_harassment"]
SETS = [*CATEGORY_SETS, "general_harm"]
DETECTION_KS = [1, 2, 3, 5, 8, 12, 17, 25, 35, 50, 80, 131]
REFUSAL_KS = [1, 3, 5, 10, 30, 131]
SEED = 0


def accepted_slots() -> dict[str, list[int]]:
    """{set: slots into units.json, in merged rank order}; "random" holds all 381 in a random order."""
    units = json.loads((HERE / "units.json").read_text())
    slot = {u["id"]: u["slot"] for u in units}
    rows = sorted(json.loads((HERE / "categories.json").read_text()), key=lambda r: r["mlp_rank"])
    out = {s: [slot[r["id"]] for r in rows if r["status"] == "accepted" and r["category"] == s] for s in SETS}
    order = list(range(len(units)))
    random.Random(SEED).shuffle(order)
    out["random"] = order
    return out


def sizes(n: int, grid: list[int]) -> list[int]:
    """The grid up to n, and n itself, so every set ends at all its neurons."""
    return sorted({k for k in grid if k < n} | {n})


def detection_sizes(name: str, n: int) -> list[int]:
    return sizes(min(n, 131) if name == "random" else n, DETECTION_KS)


def refusal_sizes(name: str, n: int) -> list[int]:
    return sizes(min(n, 131) if name == "random" else n, REFUSAL_KS)
