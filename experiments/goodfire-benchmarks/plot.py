"""Benchmark change against the first ablated layer, per part (MLP, attention, both), per band. CPU, seconds.

    python experiments/goodfire-benchmarks/plot.py [run_id]

- Reads <run_id>/intact.json and <run_id>/arms/*.json next to this script (run_id defaults to qwen1).
- One chart per benchmark and band: change in accuracy (points) against k, layers k to the last ablated.
  - Solid lines: band arms, one per part. Hollow markers at k = 0: the random control of each part.
- Metrics: `acc` for multiple choice (as Goodfire's Table 1), `flexible` for GSM8K (Qwen-1 Chat often omits `####`).
- Writes <run_id>/report.html, with every value and its ±1.96 SEM in a table (`reports.benchmarks`).
"""

import sys
from pathlib import Path

from emotion_neurons.reports import build_benchmarks_report, write_report

HERE = Path(__file__).parent


def main():
    run = HERE / (sys.argv[1] if len(sys.argv) > 1 else "qwen1")
    report = build_benchmarks_report(run)
    print(f"[saved] {write_report('benchmarks.html', report, run / 'report.html')}")


if __name__ == "__main__":
    main()
