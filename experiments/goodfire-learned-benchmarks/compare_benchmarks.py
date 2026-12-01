"""Benchmark change under learned bands against percentile bands, per depth. CPU, seconds.

    python experiments/goodfire-learned-benchmarks/compare_benchmarks.py

- Reads `<run>/arms/<arm>.json` of every benchmarks run in this folder (`scripts/benchmarks.py`).
- Per arm and benchmark: the change in accuracy against the intact model on the same items, ±1.96 x paired SEM.
  - Multiple choice reads `acc`; GSM8K reads `flexible`, as in `goodfire-benchmarks`.
  - Bold: significant (|change| above 1.96 SEM).
- Active share: the cells left as they are, from the band's score on the general held-out text (`ablation.json`),
  where that score exists. Percentile bands at k = 12 were not scored there.
- Writes results.md next to this script and prints it.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
FIRST = HERE.parent / "goodfire-learned-thresholds"
BENCHMARKS = {
    "mmlu": "acc",
    "arc_challenge": "acc",
    "arc_easy": "acc",
    "hellaswag": "acc",
    "winogrande": "acc",
    "gsm8k": "flexible",
}
MULTIPLE_CHOICE = [b for b, metric in BENCHMARKS.items() if metric == "acc"]


class Row:
    """One arm: where its record is, and where its held-out text score is (or None)."""

    def __init__(self, label: str, run: str, arm: str, held_out: Path | None):
        self.label, self.run, self.arm, self.held_out = label, run, arm, held_out

    def record(self) -> dict | None:
        path = HERE / self.run / "arms" / f"{self.arm}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def active_share(self) -> float | None:
        if self.held_out is None or not (self.held_out / "ablation.json").exists():
            return None
        ablations = json.loads((self.held_out / "ablation.json").read_text())["ablations"]
        return 1 - next(a for a in ablations if a["name"].startswith("band"))["ablated_fraction"]


def rows_at(k: int) -> list[Row]:
    last = f"L{k}-31"
    p5 = FIRST / f"baseline_k{k}_p5" if k != 12 else None
    p3 = FIRST / f"baseline_k{k}_p3" if k != 12 else None
    general = FIRST / f"ablation_k{k}_lambda2" if k != 12 else HERE / "ablation_general_k12_lambda2"
    rows = [
        Row("percentile p5/p95", "benchmarks_percentile", f"mlp_band_p5-p95_{last}", p5),
        Row("percentile p3/p97", "benchmarks_percentile", f"mlp_band_p3-p97_{last}", p3),
        Row("learned, general text, lambda 2", f"benchmarks_general_k{k}_lambda2", f"mlp_band_lo-hi_{last}", general),
    ]
    if k in (0, 24):
        # a second fit that differs only in batch order: how far a benchmark score moves from fit to fit
        seeds = HERE.parent / "goodfire-learned-thresholds-seeds" / f"ablation_k{k}_seed1"
        rows.append(
            Row(
                "learned, general text, lambda 2, seed 1",
                f"benchmarks_general_k{k}_lambda2_seed1",
                f"mlp_band_lo-hi_{last}",
                seeds,
            )
        )
    if k == 0:
        rows.append(
            Row(
                "learned, general text, lambda 8",
                "benchmarks_general_k0_lambda8",
                f"mlp_band_lo-hi_{last}",
                FIRST / "ablation_k0_lambda8",
            )
        )
    rows += [
        Row(
            "learned, general + benchmark text, lambda 2",
            f"benchmarks_bench_k{k}_lambda2",
            f"mlp_band_lo-hi_{last}",
            HERE / f"ablation_bench_k{k}_lambda2",
        ),
        Row("random control of learned general, lambda 2", f"benchmarks_general_k{k}_lambda2", f"mlp_random_lo-hi_{last}", None),
        Row("random control of learned general + benchmark", f"benchmarks_bench_k{k}_lambda2", f"mlp_random_lo-hi_{last}", None),
    ]
    return rows


def cell(change: dict) -> str:
    text = f"{change['change']:+.1f} ± {1.96 * change['sem']:.1f}"
    return f"**{text}**" if abs(change["change"]) > 1.96 * change["sem"] else text


def mean_mc(record: dict) -> float:
    return sum(record["benchmarks"][b]["changes"]["acc"]["change"] for b in MULTIPLE_CHOICE) / len(MULTIPLE_CHOICE)


def table(k: int) -> list[str]:
    head = "| arm | active share | " + " | ".join(BENCHMARKS) + " | mean of multiple choice |"
    lines = [f"### Layers {k} to 31", "", head, "|" + "---|" * (len(BENCHMARKS) + 3)]
    for row in rows_at(k):
        record = row.record()
        if record is None:
            lines.append(f"| {row.label} | not run |" + " |" * (len(BENCHMARKS) + 1))
            continue
        share = row.active_share()
        cells = [cell(record["benchmarks"][b]["changes"][metric]) for b, metric in BENCHMARKS.items()]
        lines.append(
            f"| {row.label} | {'' if share is None else f'{share:.3f}'} | " + " | ".join(cells) + f" | {mean_mc(record):+.1f} |"
        )
    return lines + [""]


def intact_line() -> str:
    path = HERE / "benchmarks_percentile" / "intact.json"
    if not path.exists():
        return "Intact: not run."
    intact = json.loads(path.read_text())["benchmarks"]
    scores = {b: 100 * intact[b]["items"][m].count("1") / len(intact[b]["items"][m]) for b, m in BENCHMARKS.items()}
    return "Intact: " + ", ".join(f"{b} {v:.1f}" for b, v in scores.items()) + "."


def main():
    lines = [intact_line(), "", "Change against intact, in points, ±1.96 x paired SEM. Bold: significant.", ""]
    for k in (0, 12, 24):
        lines += table(k)
    text = "\n".join(lines)
    (HERE / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
