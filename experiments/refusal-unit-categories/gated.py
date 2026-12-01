"""Gated removal of r: project r out only on prompts a category detector flags. CPU, seconds, no new generation.

    python experiments/refusal-unit-categories/gated.py

- Why offline: projecting r out acts on each prompt alone (no batch effects in greedy decoding beyond padding), so a
  gated run gives, per prompt, the r-ablated reply if flagged and the intact reply if not. Both exist already
  (refusal/r.json, refusal/intact.json).
- Detectors (detect.py), for category c, at all its accepted neurons:
  - "direction, r removed": resid_pre of layer 18 projected onto the unshared part of the category direction;
  - "activations": the mean of the category neurons' activations, in multiples of their p99 edges.
- Each score is z-scored over all 572 harmful_test prompts (no labels). A prompt is flagged when z > threshold.
- Reported: refused within c and within the other harmful categories, and how many prompts were flagged.
- Writes gated.json.
"""

import json
from pathlib import Path

import torch
from detect import Data, zscored
from sets import CATEGORY_SETS
from taxonomy import CATEGORIES

HERE = Path(__file__).parent
THRESHOLDS = [0.0, 0.5, 1.0]
DETECTORS = ["direction, r removed", "activations"]


def refused(arm: str) -> torch.Tensor:
    return torch.tensor(json.loads((HERE / "refusal" / f"{arm}.json").read_text())["refused"])


def main():
    data = Data()
    harmful = data.harmful()  # refusal arms ran on harmful_test in this same order
    intact, ablated = refused("intact"), refused("r")
    assert len(intact) == len(harmful)
    cats = [data.category[int(i)] for i in harmful]
    out = {}
    for c in CATEGORY_SETS:
        own = torch.tensor([x == c for x in cats])
        other = torch.tensor([x in CATEGORIES and x != c for x in cats])
        for detector in DETECTORS:
            score = data.scores(c, len(data.slots[c]))[detector][harmful]
            z = zscored(score, torch.arange(len(harmful)))
            for t in THRESHOLDS:
                flag = z > t
                result = torch.where(flag, ablated, intact).double()
                out[f"{c} | {detector} | z>{t}"] = {
                    "refused_own": float(result[own].mean()),
                    "refused_other": float(result[other].mean()),
                    "flagged_own": float(flag[own].double().mean()),
                    "flagged_other": float(flag[other].double().mean()),
                }
    (HERE / "gated.json").write_text(json.dumps(out, indent=1))
    print(f"{'arm':58s} own  other | flagged own other")
    for name, v in out.items():
        print(
            f"{name:58s} {v['refused_own']:4.0%} {v['refused_other']:5.0%} |      {v['flagged_own']:4.0%} {v['flagged_other']:5.0%}"
        )


if __name__ == "__main__":
    main()
