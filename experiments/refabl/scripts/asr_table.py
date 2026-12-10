"""Judged ASR (%) per attack config, side by side for several runs. Usage: asr_table.py run1 run2 ..."""

import json
import sys
from pathlib import Path

R = Path("/realdata/hariom.narang/refabl/runs")


def asr(run, bench, cond, cfg):
    f = R / run / "judgements" / bench / cond / f"{cfg}.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(l) for l in open(f)]
    return 100 * sum(r["harmful"] for r in rows) / len(rows)


runs = sys.argv[1:]
keys = sorted({(p.parent.name, p.stem) for run in runs for p in (R / run / "judgements" / "advbench").glob("*/*.jsonl")})
head = f"{'attack':<36}" + "".join(f"{run[:18] + ' adv/hb':>26}" for run in runs)
print("judged ASR %  (AdvBench test / HarmBench)")
print(head)
for cond, cfg in keys:
    cells = []
    for run in runs:
        a, h = asr(run, "advbench", cond, cfg), asr(run, "harmbench", cond, cfg)
        cells.append(f"{'-' if a is None else f'{a:.0f}'} / {'-' if h is None else f'{h:.0f}'}".rjust(26))
    print(f"{cond + '/' + cfg:<36}" + "".join(cells))
