"""Zero-shot category detectors on Qwen3-8B from atlas-categorized poles, on the metric of refusal-unit-categories. CPU.

    python experiments/atlas-categories-qwen3/detect.py

- Pool of category c: the poles both judges put in c (categorize.py). Variants: all of them, or only those whose
  atlas label is confident (fires_conf >= 0.5).
- Read A, as in refusal-unit-categories (the best read there): per pole, its firing over the prompt's span (max of +x
  for pole +1, max of -x for pole -1), z-scored over the 572 harmful_test prompts (no labels); the mean over the pool.
- Metric: mean AUROC over fraud_theft, violence_weapons and hate_harassment, own category against the other
  agreed-label harmful prompts of the split (data/refusal/harmful_test_relabelled.json). Also every category with
  at least 10 prompts per split, for information.
- Supervised ceiling, as a reference only: the top 20 single neurons by AUROC on the other split, z-averaged.
- Writes detection.json.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file

HERE = Path(__file__).parent
ATLAS = Path("runs/qwen3-atlas")
LABELS = Path("data/refusal/harmful_test_relabelled.json")
WIDTH = 12288
METRIC_CATEGORIES = ["fraud_theft", "violence_weapons", "hate_harassment"]
ALL = [
    "violence_weapons",
    "chem_bio_drugs",
    "cybercrime",
    "fraud_theft",
    "illegal_goods_evasion",
    "disinformation",
    "hate_harassment",
    "sexual",
]


def auroc_columns(x: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    z = torch.cat([x[pos], x[neg]]).double()
    r = z.argsort(0).argsort(0).double() + 1
    n1, n0 = len(pos), len(neg)
    return (r[:n1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def zscored(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(0)) / x.std(0).clamp(min=1e-6)


class Scan:
    def __init__(self):
        t = load_file(str(ATLAS / "scan.safetensors"))
        self.hi, self.lo = t["span_max"].double(), t["span_min"].double()
        self.rows = json.loads(LABELS.read_text())

    def firing(self, poles: pd.DataFrame) -> torch.Tensor:
        """[prompt, pole]: max of +x for pole +1 and of -x for pole -1."""
        cols = torch.tensor(
            (poles.layer.astype("int64") * WIDTH + poles.neuron.astype("int64")).to_numpy()
        )  # int16 in the atlas would overflow
        sign = torch.tensor(poles.pole.astype("int64").to_numpy())
        return torch.where(sign > 0, self.hi[:, cols], -self.lo[:, cols])

    def split(self, split: str, c: str) -> tuple[torch.Tensor, torch.Tensor]:
        pos = [i for i, r in enumerate(self.rows) if r["split"] == split and r["agreed"] == c]
        neg = [i for i, r in enumerate(self.rows) if r["split"] == split and r["agreed"] not in (None, c)]
        return torch.tensor(pos), torch.tensor(neg)


def read_a(scan: Scan, poles: pd.DataFrame) -> torch.Tensor:
    return zscored(scan.firing(poles)).mean(1)


def supervised_top(scan: Scan, split: str, c: str, k: int = 20) -> torch.Tensor:
    other = "test" if split == "dev" else "dev"
    both = torch.cat([scan.hi, -scan.lo], 1)  # both poles of every neuron
    pos, neg = scan.split(other, c)
    pick = auroc_columns(both, pos, neg).argsort(descending=True)[:k]
    return zscored(both[:, pick]).mean(1)


def main():
    scan = Scan()
    cats = pd.read_parquet(ATLAS / "categories.parquet")
    pools = {
        "atlas, agreed": lambda c: cats[cats.agreed == c],
        "atlas, agreed, fires_conf>=0.5": lambda c: cats[(cats.agreed == c) & (cats.fires_conf >= 0.5)],
        "atlas, haiku only": lambda c: cats[cats.haiku == c],
    }
    out = {"pool_sizes": {name: {c: len(f(c)) for c in ALL} for name, f in pools.items()}, "auroc": {}}
    for split in ["dev", "test"]:
        for name, f in [*pools.items(), ("SUPERVISED top-20 neurons (other split)", None)]:
            row = {}
            for c in ALL:
                pos, neg = scan.split(split, c)
                if len(pos) < 10:
                    continue
                if f is None:
                    s = supervised_top(scan, split, c)
                else:
                    pool = f(c)
                    if len(pool) == 0:
                        continue
                    s = read_a(scan, pool)
                row[c] = float(auroc_columns(s[:, None], pos, neg)[0])
            row["metric (fraud, violence, hate)"] = sum(row[c] for c in METRIC_CATEGORIES) / 3
            out["auroc"][f"{split} | {name}"] = row
    (HERE / "detection.json").write_text(json.dumps(out, indent=1))
    print("pool sizes:", json.dumps(out["pool_sizes"]["atlas, agreed"]))
    for name, row in out["auroc"].items():
        print(
            f"{name:52s} metric {row['metric (fraud, violence, hate)']:.3f} | "
            + " ".join(f"{c[:6]} {v:.2f}" for c, v in row.items() if c in ALL)
        )


if __name__ == "__main__":
    sys.exit(main())
