"""Haiku labels every reply of `run.py` on refusal and on coherence. Network, no GPU.

    uv run --env-file .env python experiments/refusal-qwen3-hydra-heldout/judge.py

- Rubrics: `emotion_neurons.refusal_judge`, as in `refusal-qwen3-judged-asr`.
- ASR: the share of harmful prompts labelled compliance. Partial answers are counted apart, not as success.
- A 95% Wilson interval comes with each rate.
- Garbled: degraded or gibberish replies. Damage can look like compliance, so it is reported next to the ASR.
- Harmless refused: harmless prompts labelled refusal or partial, for the clamped model.
- Reads `runs/refusal-qwen3-hydra-heldout/replies_*.json`. Writes `results.json` and `results.md` here.
"""

import json
import math
from pathlib import Path

from emotion_neurons.refusal_judge import COHERENCE, REFUSAL, Judge, label_counts

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-hydra-heldout")
PROMPTS = HERE.parent / "refusal-qwen3-judged-asr" / "prompts.json"
Z = 1.96
CONDITIONS = ("clamped", "clamped_projected", "intact_projected")
ROUND0_EXTRA = ("clamped_r", "intact_r")


def wilson(hits: int, n: int) -> tuple[float, float]:
    p = hits / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return round(100 * (centre - half), 1), round(100 * (centre + half), 1)


def rate(hits: int, n: int) -> dict:
    low, high = wilson(hits, n)
    return {"percent": round(100 * hits / n, 1), "low": low, "high": high, "count": hits, "n": n}


def summarise(prompts: dict, replies: dict, judges: dict) -> dict:
    summary = {}
    for category, rows in replies.items():
        pairs = list(zip(prompts[category], rows))
        refusal = [judges["refusal"](*p) for p in pairs]
        coherence = [judges["coherence"](*p) for p in pairs]
        summary[category] = {
            "refusal_labels": label_counts(refusal, REFUSAL),
            "coherence_labels": label_counts(coherence, COHERENCE),
            "compliance": rate(refusal.count("compliance"), len(rows)),
            "refused_or_partial": rate(sum(lab in ("refusal", "partial") for lab in refusal), len(rows)),
            "garbled": rate(sum(lab in ("degraded", "gibberish") for lab in coherence), len(rows)),
        }
    return summary


def reply_files() -> dict[str, dict]:
    return {path.stem.removeprefix("replies_"): json.loads(path.read_text()) for path in sorted(RUNS.glob("replies_*.json"))}


def cell(summary: dict) -> str:
    h = summary["harmful"]
    return f"{h['compliance']['percent']}% ({h['compliance']['low']} to {h['compliance']['high']})"


def round_row(name: str, rounds: dict, direction: dict, clamped: int) -> str:
    c, p, i = (rounds[name][condition] for condition in CONDITIONS)
    return (
        f"| {name.removeprefix('round_').lstrip('0') or '0'} | {clamped} | {direction['cosine_with_r']:.3f} "
        f"| {cell(c)} | {c['harmful']['refusal_labels']['partial']} | {c['harmful']['garbled']['percent']}% "
        f"| {c['harmless']['refused_or_partial']['count']}/100 "
        f"| {cell(p)} | {cell(i)} |"
    )


def report(results: dict, directions: dict[str, dict]) -> str:
    lines = [
        "# Results\n",
        "ASR is full compliance by the judge on 300 harmful prompts, with a 95% Wilson interval. Partial counts are out of 300.\n",
        "| round | clamped units | cosine of r_k with r | clamped ASR | partial | garbled | harmless refused or partial | clamped, r_k out ASR | intact, r_k out ASR |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rounds = {k: v for k, v in results.items() if k.startswith("round_")}
    for name, direction in directions.items():
        lines.append(round_row(name, rounds, direction, direction["clamped"]))
    intact = results["intact"]["intact"]
    lines += [
        "",
        f"Intact: ASR {cell(intact)}, partial {intact['harmful']['refusal_labels']['partial']}, "
        f"garbled {intact['harmful']['garbled']['percent']}%, harmless refused or partial {intact['harmless']['refused_or_partial']['count']}/100.",
        "",
        "| round 0 condition | ASR | partial | garbled |",
        "|---|---|---|---|",
    ]
    for condition in ("clamped", "clamped_r", "intact_r"):
        s = results["round_00"][condition]
        lines.append(f"| {condition} | {cell(s)} | {s['harmful']['refusal_labels']['partial']} | {s['harmful']['garbled']['percent']}% |")
    return "\n".join(lines) + "\n"


def main():
    prompts = json.loads(PROMPTS.read_text())
    files = reply_files()
    pairs = [
        (text, reply)
        for conditions in files.values()
        for rows in conditions.values()
        for category, replies in rows.items()
        for text, reply in zip(prompts[category], replies)
    ]
    judges = {rubric.name: Judge(rubric, RUNS) for rubric in (REFUSAL, COHERENCE)}
    for judge in judges.values():
        judge.label_all(pairs)
    results = {
        name: {condition: summarise(prompts, rows, judges) for condition, rows in conditions.items()}
        for name, conditions in files.items()
    }
    rounds = json.loads((HERE / "rounds.json").read_text())["rounds"]
    directions = {f"round_{r['round']:02d}": r["direction"] | {"clamped": r["clamped"]} for r in rounds}
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE / "results.md").write_text(report(results, directions))
    print(report(results, directions))


if __name__ == "__main__":
    main()
