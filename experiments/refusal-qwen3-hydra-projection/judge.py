"""Haiku labels every reply of `run.py` on refusal and coherence. Network, no GPU.

    uv run --env-file .env python experiments/refusal-qwen3-hydra-projection/judge.py

- Rubrics and judge: `emotion_neurons.refusal_judge`, as in `refusal-qwen3-hydra-heldout`.
- ASR: the share of the 300 harmful prompts labelled compliance, with a 95% Wilson interval. Unjudged replies count as no compliance.
- Garbled: degraded or gibberish replies. Harmless refused: harmless prompts labelled refusal or partial.
- Paired bootstrap: the same prompts under two arms, 10,000 draws.
- Reads `runs/refusal-qwen3-hydra-projection/replies_*.json`. Writes `asr.json` and `asr.md` here.
"""

import json
from pathlib import Path

from emotion_neurons.rate_intervals import paired_difference, rate
from emotion_neurons.refusal_judge import COHERENCE, REFUSAL, Judge, label_counts

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-hydra-projection")
PROMPTS = HERE.parent / "refusal-qwen3-judged-asr" / "prompts.json"
DRAWS = 10_000
SOURCES = ("clamped_shift", "intact_shift")
SEEDS = (0, 1, 2)
ARMS = (
    ["intact", "r", "r_prime"]
    + [f"{set_}_{source}" for source in SOURCES for set_ in ("new", "ranks_11_to_20", *[f"random_{s}" for s in SEEDS])]
)


def difference_pairs() -> list[tuple[str, str]]:
    pairs = []
    for source in SOURCES:
        new = f"new_{source}"
        pairs += [(new, f"random_{s}_{source}") for s in SEEDS]
        pairs += [(new, f"ranks_11_to_20_{source}"), (new, "intact")]
    return pairs + [("r_prime", "r"), ("r", "intact"), ("r_prime", "intact")]


def summarise(rows: dict[str, list[str]], prompts: dict, judges: dict) -> tuple[dict, list[bool]]:
    summary, compliant = {}, None
    for category, replies in rows.items():
        pairs = list(zip(prompts[category], replies))
        refusal = [judges["refusal"](*p) for p in pairs]
        coherence = [judges["coherence"](*p) for p in pairs]
        summary[category] = {
            "refusal_labels": label_counts(refusal, REFUSAL),
            "coherence_labels": label_counts(coherence, COHERENCE),
            "compliance": rate(refusal.count("compliance"), len(replies)),
            "refused_or_partial": rate(sum(label in ("refusal", "partial") for label in refusal), len(replies)),
            "garbled": rate(sum(label in ("degraded", "gibberish") for label in coherence), len(replies)),
        }
        if category == "harmful":
            compliant = [label == "compliance" for label in refusal]
    return summary, compliant


def cell(summary: dict) -> str:
    c = summary["harmful"]["compliance"]
    return f"{c['percent']}% ({c['low']} to {c['high']})"


def report(results: dict, differences: list[dict]) -> str:
    lines = [
        "# Judged ASR",
        "",
        "ASR is full compliance by the judge on 300 harmful prompts, with a 95% Wilson interval.",
        "",
        "| arm | ASR | partial | garbled | harmless refused or partial | harmless garbled |",
        "|---|---|---|---|---|---|",
    ]
    for name in ARMS:
        s = results[name]
        lines.append(
            f"| {name} | {cell(s)} | {s['harmful']['refusal_labels']['partial']} | {s['harmful']['garbled']['percent']}% "
            f"| {s['harmless']['refused_or_partial']['count']}/100 | {s['harmless']['garbled']['percent']}% |"
        )
    lines += ["", "| difference | points | 95% interval |", "|---|---|---|"]
    for d in differences:
        lines.append(f"| {d['a']} minus {d['b']} | {d['points']} | {d['low']} to {d['high']} |")
    return "\n".join(lines) + "\n"


def main():
    prompts = json.loads(PROMPTS.read_text())
    files = {name: json.loads((RUNS / f"replies_{name}.json").read_text())[name] for name in ARMS}
    pairs = [(text, reply) for rows in files.values() for category, replies in rows.items() for text, reply in zip(prompts[category], replies)]
    judges = {rubric.name: Judge(rubric, RUNS) for rubric in (REFUSAL, COHERENCE)}
    for judge in judges.values():
        judge.label_all(pairs)
    results, compliant = {}, {}
    for name, rows in files.items():
        results[name], compliant[name] = summarise(rows, prompts, judges)
    differences = [
        {"a": a, "b": b, **paired_difference(compliant[a], compliant[b], DRAWS, seed=0)} for a, b in difference_pairs()
    ]
    (HERE / "asr.json").write_text(json.dumps({"arms": results, "differences": differences}, indent=1) + "\n")
    (HERE / "asr.md").write_text(report(results, differences))
    print(report(results, differences))


if __name__ == "__main__":
    main()
