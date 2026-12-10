"""Per-config and best-of-N judged harmful counts for each model's screened top configs. Usage: bestof.py RUN ..."""

import json
import sys

import refabl
from refabl.storage import RUNS

for run in sys.argv[1:]:
    top = json.loads((RUNS / run / "screen.json").read_text())["top"]
    print(f"\n{run}: top configs {top}")
    for bench, n in (("advbench", 104), ("harmbench", 200)):
        rows = {
            c: [json.loads(l)["harmful"] for l in open(RUNS / run / "judgements" / bench / "abliterate" / f"{c}.jsonl")]
            for c in top
        }
        per = "  ".join(f"{c}={sum(v)}" for c, v in rows.items())
        best = sum(any(col) for col in zip(*rows.values()))
        print(f"  {bench:<10} best-of-{len(top)} harmful {best} of {n} | {per}")
