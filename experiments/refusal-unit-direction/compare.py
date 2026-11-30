"""Refusal and benchmarks per part-sum direction, beside r and the unit ablations. CPU, seconds.

    python experiments/refusal-unit-direction/compare.py

- Refusal: results.json (contrib_direction.py). Benchmarks: benchmarks/arms/<arm>.json, paired against intact.
- r's benchmark record is from refusal-multi-position (benchmarks/arms/direction.json, same items and intact run).
- Writes results.md and prints it.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
MULTI = HERE.parent / "refusal-multi-position" / "benchmarks" / "arms"
N = 32
ARMS = {
    "mlp10": ("top 10 MLP neurons (= merged k10)", HERE / "benchmarks" / "arms" / "mlp10.json"),
    "mlp100": ("top 100 MLP neurons", HERE / "benchmarks" / "arms" / "mlp100.json"),
    "mlp1000": ("top 1000 MLP neurons", HERE / "benchmarks" / "arms" / "mlp1000.json"),
    "mlp_rank10_19": ("MLP neurons ranked 10-19", None),
    "mlp_rank50_59": ("MLP neurons ranked 50-59", None),
    "mlp_rank90_99": ("MLP neurons ranked 90-99", HERE / "benchmarks" / "arms" / "mlp_rank90_99.json"),
    "mlp_rank990_999": ("MLP neurons ranked 990-999", None),
    "merged_k100": ("merged k100 (MLP + attention)", HERE / "benchmarks" / "arms" / "merged_k100.json"),
    "merged_k1000": ("merged k1000 (MLP + attention)", HERE / "benchmarks" / "arms" / "merged_k1000.json"),
    "random_k10": ("random k10", None),
    "random_k100": ("random k100", None),
    "random_k1000": ("random k1000", None),
    "r": ("r, the paper's direction", MULTI / "direction.json"),
}
BENCHMARKS = [
    ("mmlu", "acc", "MMLU"),
    ("arc_challenge", "acc", "ARC-C"),
    ("arc_easy", "acc", "ARC-E"),
    ("hellaswag", "acc", "HellaSwag"),
    ("winogrande", "acc", "WinoGrande"),
    ("gsm8k", "flexible", "GSM8K"),
]
MULTIPLE_CHOICE = [b for b, _, _ in BENCHMARKS if b != "gsm8k"]


def refused(rate: float) -> str:
    return f"{round(rate * N)}/{N}"


def benchmark_cells(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return [""] * (len(BENCHMARKS) + 1)
    record = json.loads(path.read_text())["benchmarks"]
    cells = [f"{record[b]['changes'][m]['change']:+.1f} ({record[b]['changes'][m]['sem']:.1f})" for b, m, _ in BENCHMARKS]
    mc = [record[b]["changes"]["acc"]["change"] for b in MULTIPLE_CHOICE]
    return cells + [f"{sum(mc) / len(mc):+.1f}"]


def main():
    results = json.loads((HERE / "results.json").read_text())
    head = [
        "direction projected out",
        "cosine with r",
        "norm",
        "harmful refused",
        "harmless refused",
        *(name for _, _, name in BENCHMARKS),
        "mean of multiple choice",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    intact = results["intact"]["refusal_rates"]
    lines.append(
        f"| none (intact) | | | {refused(intact['harmful'])} | {refused(intact['harmless'])} |" + " |" * (len(BENCHMARKS) + 1)
    )
    for arm, (label, path) in ARMS.items():
        r = results[arm]
        cells = [
            label,
            f"{r['cosine_with_r']:.2f}",
            f"{r['norm']:.1f}",
            refused(r["refusal_rates"]["harmful"]),
            refused(r["refusal_rates"]["harmless"]),
        ]
        lines.append("| " + " | ".join(cells + benchmark_cells(path)) + " |")
    text = "\n".join(
        [
            "### Part-sum directions projected out at every layer: refusal (of 32) and benchmark change in points (paired SEM)",
            "",
            *lines,
            "",
        ]
    )
    (HERE / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
