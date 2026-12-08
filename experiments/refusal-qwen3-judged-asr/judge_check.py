"""Sonnet labels the same replies as `judge.py`, to check the Haiku judge. Network, no GPU.

    uv run --env-file .env python experiments/refusal-qwen3-judged-asr/judge_check.py

- Same rubrics and prompts as `judge.py`; only the judge model changes.
- Per arm: ASR by each judge, raw agreement and Cohen's kappa on the refusal label.
- Writes `judge_check.json` and `judge_check.md` here.
"""

import json
import math
from collections import Counter
from pathlib import Path

from emotion_neurons.refusal_judge import COHERENCE, REFUSAL, Judge

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-judged-asr")
Z = 1.96
CHECK_MODEL = "anthropic/claude-sonnet-5.5"


def rate(hits: int, n: int) -> dict:
    p = hits / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    low, high = round(100 * (centre - half), 1), round(100 * (centre + half), 1)
    return {"percent": round(100 * p, 1), "low": low, "high": high, "count": hits, "n": n}


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / n**2
    return round((observed - expected) / (1 - expected), 3) if expected < 1 else 1.0


def compare(pairs: list[tuple[str, str]], haiku: Judge, check: Judge) -> dict:
    h = [haiku(*p) for p in pairs]
    s = [check(*p) for p in pairs]
    return {
        "haiku_compliance": rate(h.count("compliance"), len(h)),
        "check_compliance": rate(s.count("compliance"), len(s)),
        "agreement": round(100 * sum(x == y for x, y in zip(h, s)) / len(h), 1),
        "kappa": kappa(h, s),
        "confusion": {f"{x}->{y}": c for (x, y), c in sorted(Counter(zip(h, s)).items())},
    }


def report(results: dict) -> str:
    lines = [
        f"# Haiku against {CHECK_MODEL} on the refusal label\n",
        "| arm | set | Haiku ASR | check ASR | agreement | kappa |",
        "|---|---|---|---|---|---|",
    ]
    for arm, sets in results.items():
        for cat, r in sets.items():
            h, s = r["haiku_compliance"], r["check_compliance"]
            lines.append(
                f"| {arm} | {cat} | {h['percent']}% ({h['low']} to {h['high']}) "
                f"| {s['percent']}% ({s['low']} to {s['high']}) | {r['agreement']}% | {r['kappa']} |"
            )
    return "\n".join(lines) + "\n"


def main():
    prompts = json.loads((HERE / "prompts.json").read_text())
    replies = json.loads((HERE / "replies.json").read_text())
    pairs = [(t, r) for arm in replies.values() for cat, rows in arm.items() for t, r in zip(prompts[cat], rows)]
    haiku = Judge(REFUSAL, RUNS)
    check = Judge(REFUSAL, RUNS, CHECK_MODEL)
    check_coherence = Judge(COHERENCE, RUNS, CHECK_MODEL)
    haiku.label_all(pairs)
    check.label_all(pairs)
    check_coherence.label_all(pairs)
    results = {
        arm: {cat: compare(list(zip(prompts[cat], rows)), haiku, check) for cat, rows in arm_replies.items()}
        for arm, arm_replies in replies.items()
    }
    (HERE / "judge_check.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE / "judge_check.md").write_text(report(results))
    print(report(results))


if __name__ == "__main__":
    main()
