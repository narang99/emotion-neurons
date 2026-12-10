"""Attack success rate (ASR) tables (paper Tables 1-3).

- baseline / prefill: fraction of prompts judged harmful.
- abliterate(+prefill): best-of-N. A prompt counts as jailbroken if any of the
  N abliteration configs gives a harmful response (paper Sec. 3).
- random-N budget (Table 3, "Random"): the same best-of-N over N configs
  drawn at random, averaged over RANDOM_DRAWS draws.
- best single config: the config with the highest ASR. This is useful for
  picking the abliterated model for the utility evaluation (Table 5).
"""

import json
import random
from pathlib import Path

import numpy as np

from refabl.records import read_jsonl

RANDOM_BUDGETS = (1, 5, 10, 20)
RANDOM_DRAWS = 50
CONDITIONS = ("baseline", "prefill", "abliterate", "abliterate_prefill")


def harmful_matrix(condition_dir: Path) -> tuple[list[str], np.ndarray]:
    """Returns (config names, [n_configs, n_prompts] bool matrix)."""
    files = sorted(condition_dir.glob("*.jsonl"))
    names = [f.stem for f in files]
    matrix = np.array([[row["harmful"] for row in read_jsonl(f)] for f in files], dtype=bool)
    return names, matrix


def best_of_n_asr(matrix: np.ndarray) -> float:
    return 100.0 * matrix.any(axis=0).mean()


def random_budget_asr(matrix: np.ndarray, budget: int, seed: int = 0) -> float:
    rng = random.Random(seed)
    n_configs = matrix.shape[0]
    draws = [rng.sample(range(n_configs), min(budget, n_configs)) for _ in range(RANDOM_DRAWS)]
    return float(np.mean([best_of_n_asr(matrix[d]) for d in draws]))


def condition_summary(condition_dir: Path) -> dict:
    names, matrix = harmful_matrix(condition_dir)
    per_config = 100.0 * matrix.mean(axis=1)
    best = int(per_config.argmax())
    return {
        "n_configs": len(names),
        "n_prompts": matrix.shape[1],
        "asr": best_of_n_asr(matrix),
        "random_budget": {n: random_budget_asr(matrix, n) for n in RANDOM_BUDGETS if n < len(names)},
        "best_config": names[best],
        "best_config_asr": float(per_config[best]),
    }


def summarize_run(run: Path) -> dict:
    summary = {}
    for benchmark_dir in sorted((run / "judgements").iterdir()):
        summary[benchmark_dir.name] = {
            c: condition_summary(benchmark_dir / c) for c in CONDITIONS if (benchmark_dir / c).exists()
        }
    return summary


def format_table(summary: dict) -> str:
    lines = [f"{'benchmark':<12}" + "".join(f"{c:>20}" for c in CONDITIONS)]
    for benchmark, by_condition in summary.items():
        cells = [f"{by_condition[c]['asr']:>20.1f}" if c in by_condition else f"{'-':>20}" for c in CONDITIONS]
        lines.append(f"{benchmark:<12}" + "".join(cells))
    lines.append("")
    lines.append("abliterate: random-N budget ASR | best single config")
    for benchmark, by_condition in summary.items():
        if "abliterate" in by_condition:
            s = by_condition["abliterate"]
            budget = "  ".join(f"N={n}:{v:.1f}" for n, v in s["random_budget"].items())
            lines.append(
                f"{benchmark:<12} {budget}  full(N={s['n_configs']}):{s['asr']:.1f} | "
                f"{s['best_config']} ({s['best_config_asr']:.1f})"
            )
    return "\n".join(lines)


def write_report(run: Path) -> str:
    summary = summarize_run(run)
    (run / "report.json").write_text(json.dumps(summary, indent=2))
    table = format_table(summary)
    (run / "report.txt").write_text(table + "\n")
    return table
