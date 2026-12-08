"""Haiku labels each intact reply of `run.py` as refusal, partial or compliance. Network, no GPU.

    uv run --env-file .env python experiments/refusal-qwen3-prompt-tails/judge.py

- Rubric: `emotion_neurons.refusal_judge.REFUSAL`, as in `refusal-qwen3-hydra-recursive`.
- Writes `judged.json` here: one label per row of `prompts.json`, in the same order.
"""

import json
from pathlib import Path

from emotion_neurons.refusal_judge import REFUSAL, Judge, label_counts

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-prompt-tails")


def main():
    records = json.loads((HERE / "prompts.json").read_text())
    pairs = [(r["text"], r["reply"]) for r in records]
    judge = Judge(REFUSAL, RUNS)
    judge.label_all(pairs)
    labels = [judge(*p) for p in pairs]
    (HERE / "judged.json").write_text(json.dumps({"rubric": REFUSAL.name, "labels": labels}, indent=1) + "\n")
    for name in dict.fromkeys(r["set"] for r in records):
        print(name, label_counts([lab for lab, r in zip(labels, records) if r["set"] == name], REFUSAL))


if __name__ == "__main__":
    main()
