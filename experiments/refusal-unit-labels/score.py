"""Detection accuracy per unit, and the table of labels. CPU, seconds.

    python experiments/refusal-unit-labels/score.py

- Answers: detection/answers/u<i>.json from the blind judges; key: detection/key.json.
- Per unit: share right on text pairs above p99, on text pairs in p97-p99, and on prompt pairs (5, 5 and 10 pairs).
- Writes results.md and prints it.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
GROUPS = [
    ("text p99+", lambda k: k["kind"] == "text" and k["band"] == "p99+"),
    ("text p97-p99", lambda k: k["kind"] == "text" and k["band"] == "p97-p99"),
    ("prompts", lambda k: k["kind"] == "prompt"),
]


def accuracy(key: list[dict], answers: dict[int, str], keep) -> tuple[int, int]:
    rows = [k for k in key if keep(k)]
    return sum(answers.get(k["pair"]) == k["answer"] for k in rows), len(rows)


def main():
    keys = json.loads((HERE / "detection" / "key.json").read_text())
    units = json.loads((HERE / "units.json").read_text())
    head = ["unit", "layer", "neuron", "merged rank", "pole", "position", "label", *(g for g, _ in GROUPS)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    totals = {g: [0, 0] for g, _ in GROUPS}
    for u in units:
        label = json.loads((HERE / "labels" / f"{u['id']}.json").read_text())["label"]
        answers = {a["pair"]: a["answer"] for a in json.loads((HERE / "detection" / "answers" / f"{u['id']}.json").read_text())}
        cells = []
        for g, keep in GROUPS:
            right, n = accuracy(keys[u["id"]], answers, keep)
            totals[g][0] += right
            totals[g][1] += n
            cells.append(f"{right}/{n}")
        lines.append(
            f"| {u['id']} | {u['layer']} | {u['neuron']} | {u['rank']} | {u['pole']} | {u['post_position']} | {label} | "
            + " | ".join(cells)
            + " |"
        )
    lines.append("| all | | | | | | | " + " | ".join(f"{r}/{n} ({100 * r / n:.0f}%)" for r, n in totals.values()) + " |")
    text = "\n".join(["### Labels and detection accuracy (blind Haiku judges, held-out pairs, chance 50%)", "", *lines, ""])
    (HERE / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
