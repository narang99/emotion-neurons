"""The metric to climb: zero-shot detection of harm categories on relabelled harmful_test. CPU, seconds.

    python experiments/refusal-unit-categories/metric.py [--split dev|test]

- Labels: data/refusal/harmful_test_relabelled.json, the prompts both judges agree on. Climb on "dev"; "test" is read
  once at the end.
- Per category c of CATEGORY_SETS: AUROC of a detector's score, the dev prompts labelled c against the dev prompts with
  any other agreed label (harmful only). The metric is the mean over the three categories.
- Detectors are zero shot: they use the neurons' labels and the unlabelled prompts only (z-scores are taken over all
  572 harmful_test prompts, without labels). The supervised probe (difference of means, fit on the other split) is
  the ceiling, not a candidate.
- Each run appends its rows to metric_log.jsonl, so the climb is kept.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch
from detect import auroc
from sets import CATEGORY_SETS

HERE = Path(__file__).parent
LABELS = Path("data/refusal/harmful_test_relabelled.json")
LOG = HERE / "metric_log.jsonl"

Score = torch.Tensor  # [harmful_test prompt]


class Labels:
    def __init__(self, split: str):
        rows = json.loads(LABELS.read_text())
        self.split = split
        self.label = [r["agreed"] if r["split"] == split else None for r in rows]
        self.other_split = [r["agreed"] if r["split"] not in (split, None) else None for r in rows]

    def pos(self, c: str) -> torch.Tensor:
        return torch.tensor([i for i, x in enumerate(self.label) if x == c])

    def neg(self, c: str) -> torch.Tensor:
        return torch.tensor([i for i, x in enumerate(self.label) if x is not None and x != c])


def evaluate(labels: Labels, scores: dict[str, Score]) -> dict[str, float]:
    """{category: AUROC, "mean": ...} for one detector's score per category."""
    out = {c: auroc(scores[c][labels.pos(c)], scores[c][labels.neg(c)]) for c in CATEGORY_SETS}
    out["mean"] = sum(out[c] for c in CATEGORY_SETS) / len(CATEGORY_SETS)
    return out


def supervised(labels: Labels, x: torch.Tensor) -> dict[str, float]:
    """Ceiling: difference of means fit on the other split's labels, scored on this split. x: [prompt, feature]."""
    fit = [r for r in labels.other_split]
    scores = {}
    for c in CATEGORY_SETS:
        pos = torch.tensor([i for i, y in enumerate(fit) if y == c])
        neg = torch.tensor([i for i, y in enumerate(fit) if y is not None and y != c])
        scores[c] = x @ (x[pos].mean(0) - x[neg].mean(0))
    return evaluate(labels, scores)


def log_rows(split: str, rows: dict[str, dict[str, float]]) -> None:
    with LOG.open("a") as f:
        for name, v in rows.items():
            f.write(json.dumps({"split": split, "detector": name} | v) + "\n")


def report(split: str, rows: dict[str, dict[str, float]]) -> None:
    print(f"{'detector':55s} {'mean':>6s} " + " ".join(f"{c[:8]:>8s}" for c in CATEGORY_SETS))
    for name, v in sorted(rows.items(), key=lambda kv: -kv[1]["mean"]):
        print(f"{name:55s} {v['mean']:6.3f} " + " ".join(f"{v[c]:8.3f}" for c in CATEGORY_SETS))


def run(split: str, detectors: dict[str, Callable[[], dict[str, Score]]], ceiling: torch.Tensor | None = None) -> dict:
    labels = Labels(split)
    rows = {name: evaluate(labels, make()) for name, make in detectors.items()}
    if ceiling is not None:
        rows["CEILING supervised diff-of-means"] = supervised(labels, ceiling)
    log_rows(split, rows)
    report(split, rows)
    return rows


def main():
    from detectors import baseline_detectors, resid_features

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    args = parser.parse_args()
    run(args.split, baseline_detectors(), ceiling=resid_features())


if __name__ == "__main__":
    main()
