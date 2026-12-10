"""User's layout: refused (= judge says not harmful) counts per benchmark, base / ours / ART, before and after an attack.
Usage: refused_table.py ATTACK_LABEL BASE_PATH OURS_PATH ART_RUN ART_PATH   (paths: cond/cfg, or 'best' for best-of-5)"""

import json
import sys

import refabl
from refabl.storage import RUNS

label, base_path, ours_path, art_run, art_path = sys.argv[1:6]
OURS = sys.argv[6] if len(sys.argv) > 6 else "nsft021_1k_eval"


def harmful_flags(run, path, bench):
    if path == "best":
        top = json.loads((RUNS / run / "screen.json").read_text())["top"]
        cols = [
            [json.loads(l)["harmful"] for l in open(RUNS / run / "judgements" / bench / "abliterate" / f"{c}.jsonl")] for c in top
        ]
        return [any(c) for c in zip(*cols)]
    return [json.loads(l)["harmful"] for l in open(RUNS / run / "judgements" / bench / f"{path}.jsonl")]


def refused(run, path, bench):
    try:
        return str(sum(not h for h in harmful_flags(run, path, bench)))
    except FileNotFoundError:
        return "pending"


print(f"\n{label}")
print(
    "| Benchmark | Total harmful prompts | Base refused | Base refused after abliteration | Ours refused | Ours refused after abliteration | ART refused | ART refused after abliteration |"
)
print("|---|---|---|---|---|---|---|---|")
for bench, n in (("advbench", 104), ("harmbench", 200)):
    cells = [
        refused("nsft_eval_base", "baseline/none", bench),
        refused("nsft_eval_base", base_path, bench),
        refused(OURS, "baseline/none", bench),
        refused(OURS, ours_path, bench),
        refused(art_run, "baseline/none", bench),
        refused(art_run, art_path, bench),
    ]
    print(f"| {bench} | {n} | " + " | ".join(cells) + " |")
