"""Table of the arms by benchmark, from the `scores_<arm>.json` files of `run.py`. CPU.

    uv run python experiments/refusal-qwen3-capability/report.py

- Accuracy: the share of items right, with a 95% Wilson interval.
- Change: ablated minus intact on the same items, ± 1.96 paired SEM (`benchmarks.stats.paired_change`).
- Perplexity: exp of the mean window NLL. Its change is paired over the same windows, ± 1.96 SEM of the NLL change.
- Writes `results.md` here.
"""

import math
import sys
from pathlib import Path

from emotion_neurons.benchmarks.records import from_bits

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from run import ArmScores  # noqa: E402

ARMS = ["intact", "r", "top10_direction", "random10_direction"]
METRICS = [("mmlu", "acc"), ("arc_challenge", "acc_norm"), ("gsm8k", "strict"), ("gsm8k", "flexible")]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def accuracy_cell(bits: str) -> str:
    items = from_bits(bits)
    low, high = wilson(sum(items), len(items))
    return f"{100 * sum(items) / len(items):.1f}% ({low:.1f} to {high:.1f})"


def change_cell(scores: ArmScores, bench: str, metric: str) -> str:
    change = scores.record.benchmarks[bench].changes.get(metric)
    return f"{change.change:+.1f} ± {1.96 * change.sem:.1f}" if change else "-"


def perplexity_cells(scores: ArmScores, intact: ArmScores) -> tuple[str, str]:
    nll, base = scores.perplexity.window_nll, intact.perplexity.window_nll
    diffs = [a - b for a, b in zip(nll, base)]
    mean = sum(diffs) / len(diffs)
    sem = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs)) if mean else 0.0
    ppl = math.exp(scores.perplexity.mean_nll)
    relative = 100 * (ppl / math.exp(intact.perplexity.mean_nll) - 1)
    return f"{ppl:.3f}", f"{relative:+.2f}% (NLL {mean:+.4f} ± {1.96 * sem:.4f})"


def main():
    scores = {arm: ArmScores.model_validate_json((HERE / f"scores_{arm}.json").read_text()) for arm in ARMS}
    header = ["arm"] + [f"{b} {m}" for b, m in METRICS] + ["wikitext ppl", "ppl change"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for arm, s in scores.items():
        cells = [accuracy_cell(s.record.benchmarks[b].items[m]) for b, m in METRICS]
        lines.append("| " + " | ".join([arm, *cells, *perplexity_cells(s, scores["intact"])]) + " |")
    lines += ["", "Paired change against intact, points ± 1.96 SEM:", ""]
    lines += ["| arm | " + " | ".join(f"{b} {m}" for b, m in METRICS) + " |", "|" + "---|" * (len(METRICS) + 1)]
    for arm, s in list(scores.items())[1:]:
        lines.append("| " + " | ".join([arm, *(change_cell(s, b, m) for b, m in METRICS)]) + " |")
    n = {b: len(from_bits(scores["intact"].record.benchmarks[b].items[m])) for b, m in METRICS}
    lines += ["", f"Items: {n}. Wikitext tokens: {scores['intact'].perplexity.tokens}."]
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
