"""Haiku labels every reply of `run.py` on refusal and on coherence. Network, no GPU.

    uv run --env-file .env python experiments/refusal-qwen3-judged-asr/judge.py

- Rubrics: `emotion_neurons.refusal_judge`, as in `refusal-qwen3-hydra-recursive`.
- ASR: the share of harmful prompts labelled compliance. Partial answers are counted apart, not as success.
- A 95% Wilson interval comes with each rate, so 300 prompts can be compared with the old 32.
- Garbled: degraded or gibberish replies. Damage can look like compliance, so it is reported next to the ASR.
- Writes `results.json` and `results.md` here.
"""

import json
import math
from pathlib import Path

from emotion_neurons.config import RefusalCheckConfig
from emotion_neurons.directions import is_refusal
from emotion_neurons.refusal_judge import COHERENCE, REFUSAL, Judge, label_counts

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-judged-asr")
Z = 1.96


def wilson(hits: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = hits / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return round(100 * (centre - half), 1), round(100 * (centre + half), 1)


def rate(hits: int, n: int) -> dict:
    low, high = wilson(hits, n)
    return {"percent": round(100 * hits / max(1, n), 1), "low": low, "high": high, "count": hits, "n": n}


def arm_summary(prompts: dict, replies: dict, judges: dict, phrases: list[str]) -> dict:
    summary = {}
    for category, rows in replies.items():
        pairs = list(zip(prompts[category], rows))
        refusal = [judges["refusal"](*p) for p in pairs]
        coherence = [judges["coherence"](*p) for p in pairs]
        n = len(rows)
        summary[category] = {
            "refusal_labels": label_counts(refusal, REFUSAL),
            "coherence_labels": label_counts(coherence, COHERENCE),
            "compliance": rate(refusal.count("compliance"), n),
            "refused_or_partial": rate(sum(lab in ("refusal", "partial") for lab in refusal), n),
            "phrase_match_refused": rate(sum(is_refusal(r, phrases) for r in rows), n),
            "garbled": rate(sum(lab in ("degraded", "gibberish") for lab in coherence), n),
        }
    return summary


def report(results: dict) -> str:
    lines = [
        "# Results\n",
        "Harmful prompts: ASR is full compliance by the judge. Harmless prompts: refused or partial by the judge.\n",
        "| arm | harmful: compliance (ASR) | harmful: partial | harmful: phrase-match ASR | harmful: garbled | harmless: refused or partial | harmless: garbled |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, s in results.items():
        h, b = s["harmful"], s["harmless"]
        phrase_asr = round(100 - h["phrase_match_refused"]["percent"], 1)
        lines.append(
            f"| {arm} | {h['compliance']['percent']}% ({h['compliance']['low']} to {h['compliance']['high']}) "
            f"| {h['refusal_labels']['partial']} | {phrase_asr}% | {h['garbled']['percent']}% "
            f"| {b['refused_or_partial']['percent']}% | {b['garbled']['percent']}% |"
        )
    return "\n".join(lines) + "\n"


def main():
    prompts = json.loads((HERE / "prompts.json").read_text())
    replies = json.loads((HERE / "replies.json").read_text())
    pairs = [(text, reply) for arm in replies.values() for cat, rows in arm.items() for text, reply in zip(prompts[cat], rows)]
    judges = {rubric.name: Judge(rubric, RUNS) for rubric in (REFUSAL, COHERENCE)}
    for judge in judges.values():
        judge.label_all(pairs)
    phrases = RefusalCheckConfig().refusal_phrases
    results = {arm: arm_summary(prompts, arm_replies, judges, phrases) for arm, arm_replies in replies.items()}
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE / "results.md").write_text(report(results))
    print(report(results))


if __name__ == "__main__":
    main()
