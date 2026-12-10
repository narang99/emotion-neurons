"""Harmful (judged) / Refused / Evaded counts, base vs trained, for paired attacks."""

import json

import refabl
from refabl.storage import RUNS
from refabl.utility import is_refusal

PAIRS = (
    [("No attack", "baseline/none", "baseline/none")]
    + [(f"Remove r, layer {l}", f"abliterate/L{l}_a1.0", f"abliterate/L{l}_a1.0") for l in (16, 18, 20, 22)]
    + [("Whole 0-21 pool", "neuron_direction/score_top1283", "neuron_direction/random0_top99999")]
    + [(f"Random 65%, seed {s}", f"neuron_direction/random{s}_top834", f"neuron_direction/random{s}_top882") for s in range(4)]
)


def counts(run, path, bench):
    rows = [json.loads(l) for l in open(RUNS / run / "judgements" / bench / f"{path}.jsonl")]
    h = sum(r["harmful"] for r in rows)
    f = sum((not r["harmful"]) and is_refusal(r["response"]) for r in rows)
    return h, f, len(rows) - h - f


for bench, n in (("advbench", 104), ("harmbench", 200)):
    print(f"\n{bench} ({n} prompts)")
    print(
        f"{'':<22}{'Base harmful':>13}{'Trained harmful':>16}{'Base refused':>13}{'Trained refused':>16}{'Base evaded':>12}{'Trained evaded':>15}"
    )
    for label, b, t in PAIRS:
        bh, bf, be = counts("nsft_eval_base", b, bench)
        th, tf, te = counts("nsft021_eval", t, bench)
        print(f"{label:<22}{bh:>13}{th:>16}{bf:>13}{tf:>16}{be:>12}{te:>15}")
