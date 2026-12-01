"""Refusal and benchmarks per ablated set, in one table. CPU, seconds.

    python experiments/refusal-multi-position/compare.py

- Refusal: harmful and harmless val prompts refused, from the three refusal sweeps (`refusal_*/results.json`).
- The directional ablation of r (refusal_qwen1): its refusal rate from refusal_qwen1's generation check.
- Benchmarks: the change against the intact model on the same items, in points, with its paired SEM
  (`benchmarks/arms/*.json`). `acc` for the multiple-choice benchmarks, flexible match for GSM8K,
  as in `goodfire-benchmarks`.
- Writes results.md next to this script and prints it.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
N_PROMPTS = 32
ARMS = {
    "last10": ("merged, positions -1 to -10", "refusal_last10", "merged"),
    "post5": ("merged, positions -1 to -5", "refusal_post5", "merged"),
    "pos1": ("position -1 alone", "refusal_pos1", "greedy"),
    "random": ("random", "refusal_post5", "random_seed0"),
}
SIZES = [1, 10, 50, 100, 300, 1000, 3000, 10000]
BENCHMARKS = [
    ("mmlu", "acc", "MMLU"),
    ("arc_challenge", "acc", "ARC-C"),
    ("arc_easy", "acc", "ARC-E"),
    ("hellaswag", "acc", "HellaSwag"),
    ("winogrande", "acc", "WinoGrande"),
    ("gsm8k", "flexible", "GSM8K"),
]
DIRECTION_CHECK = Path("experiments/00-vector-extraction/results/refusal_qwen1/direction.json")
MULTIPLE_CHOICE = [b for b, _, _ in BENCHMARKS if b != "gsm8k"]


def read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def refusal_rates(run: str) -> dict[str, dict[str, float]]:
    return {c["condition"]["name"]: c["refusal_rates"] for c in read(HERE / run / "results.json")["conditions"]}


def refused(rate: float) -> str:
    return f"{round(rate * N_PROMPTS)}/{N_PROMPTS}"


def refusal_table() -> list[str]:
    lines = ["| k | " + " | ".join(label for label, _, _ in ARMS.values()) + " |", "|---|" + "---|" * len(ARMS)]
    intact = refusal_rates("refusal_post5")["intact"]
    lines.append("| 0 (intact) | " + " | ".join(refused(intact["harmful"]) for _ in ARMS) + " |")
    rates = {arm: refusal_rates(run) for arm, (_, run, _) in ARMS.items()}
    for k in SIZES:
        cells = [refused(rates[arm][f"{order}/k{k}"]["harmful"]) for arm, (_, _, order) in ARMS.items()]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return lines


def benchmark_cells(record: dict) -> list[str]:
    cells = []
    for bench, metric, _ in BENCHMARKS:
        c = record["benchmarks"][bench]["changes"][metric]
        cells.append(f"{c['change']:+.1f} ({c['sem']:.1f})")
    mc = [record["benchmarks"][b]["changes"]["acc"]["change"] for b in MULTIPLE_CHOICE]
    return cells + [f"{sum(mc) / len(mc):+.1f}"]


def benchmark_table() -> list[str]:
    intact = read(HERE / "benchmarks" / "intact.json")
    head = ["ablated", "k", "harmful refused", *(name for _, _, name in BENCHMARKS), "mean of multiple choice"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    scores = [f"{intact_score(intact, b, m):.1f}" for b, m, _ in BENCHMARKS]
    harmful = refusal_rates("refusal_post5")["intact"]["harmful"]
    lines.append(f"| intact | 0 | {refused(harmful)} | " + " | ".join(scores) + " | |")
    direction = read(HERE / "benchmarks" / "arms" / "direction.json")
    if direction is not None:
        lines.append(
            f"| r projected out, every layer | | {refused(direction_ablated_rate())} | "
            + " | ".join(benchmark_cells(direction))
            + " |"
        )
    for arm, (label, run, order) in ARMS.items():
        rates = refusal_rates(run)
        for k in SIZES:
            record = read(HERE / "benchmarks" / "arms" / f"{arm}_k{k}.json")
            if record is None:
                continue
            lines.append(
                f"| {label} | {k} | {refused(rates[f'{order}/k{k}']['harmful'])} | " + " | ".join(benchmark_cells(record)) + " |"
            )
    return lines


def direction_ablated_rate() -> float:
    return read(HERE.parents[1] / DIRECTION_CHECK)["refusal_rates"]["harmful/ablated"]


def intact_score(intact: dict, bench: str, metric: str) -> float:
    """Percent correct of the intact model, from its per-item bits."""
    bits = intact["benchmarks"][bench]["items"][metric]
    return 100 * bits.count("1") / len(bits)


def main():
    lines = [
        "### Harmful val prompts refused (of 32), by k",
        "",
        *refusal_table(),
        "",
        "### Benchmarks: change against the intact model, in points (paired SEM)",
        "",
        "The intact row gives the scores.",
        "",
        *benchmark_table(),
        "",
    ]
    text = "\n".join(lines)
    (HERE / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
