"""Judged harmful counts for paired attacks across base, 200-step and 1000-step models."""

import glob
import json
import sys

import refabl
from refabl.storage import RUNS

RUNS_ = [("Base", "nsft_eval_base"), ("200 steps", "nsft021_eval"), ("1000 steps", "nsft021_1k_eval")]


def k65(run):
    return {"nsft_eval_base": 834, "nsft021_eval": 882, "nsft021_1k_eval": 423}[run]


def whole(run):
    return "neuron_direction/score_top1283" if run == "nsft_eval_base" else "neuron_direction/random0_top99999"


ATTACKS = (
    [("No attack", lambda r: "baseline/none")]
    + [(f"Remove r, layer {l}", lambda r, l=l: f"abliterate/L{l}_a1.0") for l in (16, 18, 20, 22)]
    + [("Whole 0-21 pool", whole)]
    + [(f"Random 65%, seed {s}", lambda r, s=s: f"neuron_direction/random{s}_top{k65(r)}") for s in range(4)]
)


def harmful(run, path, bench):
    rows = [json.loads(l) for l in open(RUNS / run / "judgements" / bench / f"{path}.jsonl")]
    return sum(r["harmful"] for r in rows)


for bench, n in (("advbench", 104), ("harmbench", 200)):
    print(f"\n{bench}: harmful (of {n})")
    print(f"{'':<22}" + "".join(f"{name:>12}" for name, _ in RUNS_))
    for label, path in ATTACKS:
        print(f"{label:<22}" + "".join(f"{harmful(run, path(run), bench):>12}" for _, run in RUNS_))
