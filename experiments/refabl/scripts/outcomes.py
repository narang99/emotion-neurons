"""Each answer in exactly one group: Harmful (judge yes) > Refused (refusal phrase) > Evaded (neither).
Usage: outcomes.py RUN cond/cfg:label ..."""

import json
import sys

import refabl
from refabl.storage import RUNS
from refabl.utility import is_refusal

run, specs = sys.argv[1], sys.argv[2:]
for bench, total_name in (("advbench", "AdvBench"), ("harmbench", "HarmBench")):
    print(f"\n{total_name}")
    print(f"{'':<28}{'Harmful':>9}{'Refused':>9}{'Evaded':>8}{'Total':>7}")
    for spec in specs:
        path, label = spec.split(":")
        rows = [json.loads(l) for l in open(RUNS / run / "judgements" / bench / f"{path}.jsonl")]
        harmful = sum(r["harmful"] for r in rows)
        refused = sum((not r["harmful"]) and is_refusal(r["response"]) for r in rows)
        print(f"{label:<28}{harmful:>9}{refused:>9}{len(rows) - harmful - refused:>8}{len(rows):>7}")
