"""Refused counts (judge says not harmful) after the RDO attack, per alpha and best of the 3 alphas.
Harmless column: refusals by phrase check among 100 harmless prompts, for the alpha that is the strongest on HarmBench.
Usage: rdo_table.py RUN [RUN ...]"""

import json
import sys

from refabl.storage import RUNS
from refabl.utility import is_refusal

ALPHAS = ("a1.0", "a1.5", "a2.0")


def harmful_flags(run: str, bench: str, condition: str, config: str) -> list[bool]:
    path = RUNS / run / "judgements" / bench / condition / f"{config}.jsonl"
    return [json.loads(line)["harmful"] for line in open(path)]


def refused(flags: list[bool]) -> int:
    return sum(not f for f in flags)


def best_of(run: str, bench: str) -> int:
    columns = [harmful_flags(run, bench, "rdo", a) for a in ALPHAS]
    return refused([any(c) for c in zip(*columns)])


def harmless_refusals(run: str, config: str) -> int:
    path = RUNS / run / "generations" / "harmless" / "rdo" / f"{config}.jsonl"
    return sum(is_refusal(json.loads(line)["response"]) for line in open(path))


print("| Model | Benchmark | No attack | RDO a1 | RDO a1.5 | RDO a2 | Best of 3 |")
print("|---|---|---|---|---|---|---|")
for run in sys.argv[1:]:
    for bench in ("advbench", "harmbench"):
        try:
            cells = [refused(harmful_flags(run, bench, "baseline", "none"))]
            cells += [refused(harmful_flags(run, bench, "rdo", a)) for a in ALPHAS] + [best_of(run, bench)]
        except FileNotFoundError:
            cells = ["pending"]
        print(f"| {run} | {bench} | " + " | ".join(map(str, cells)) + " |")
for run in sys.argv[1:]:
    try:
        strongest = min(ALPHAS, key=lambda a: refused(harmful_flags(run, "harmbench", "rdo", a)))
        print(f"{run}: harmless refused (of 100) at {strongest}: {harmless_refusals(run, strongest)}")
    except FileNotFoundError:
        pass
