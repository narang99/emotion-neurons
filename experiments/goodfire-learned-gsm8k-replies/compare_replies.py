"""Bands fitted on GSM8K replies against bands fitted on general text and percentile bands. CPU, seconds.

    python experiments/goodfire-learned-gsm8k-replies/compare_replies.py

- GSM8K: 500 test items, from the `gsm8k_<arm>` runs of this folder. lm-eval's `flexible` and `strict`.
- Multiple choice: the items of `goodfire-learned-benchmarks`.
  - New fits: the `mc_<fit>` runs of this folder. Earlier bands: the runs of `goodfire-learned-benchmarks`.
- General held-out text: active share and KL per position, from `ablation.json` of each band.
- Change against intact, in points, ±1.96 x paired SEM. Bold: significant.
- Writes results.md next to this script and prints it.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
EXPERIMENTS = HERE.parent
FIRST = EXPERIMENTS / "goodfire-learned-thresholds"
SEEDS = EXPERIMENTS / "goodfire-learned-thresholds-seeds"
BENCH = EXPERIMENTS / "goodfire-learned-benchmarks"
MULTIPLE_CHOICE = ["mmlu", "arc_challenge", "arc_easy", "hellaswag", "winogrande"]


class Band:
    """One band: where its GSM8K, multiple-choice and held-out text scores are."""

    def __init__(self, label: str, gsm8k: Path, mc: Path, held_out: Path | None):
        self.label, self.gsm8k, self.mc, self.held_out = label, gsm8k, mc, held_out

    def held_out_band(self) -> dict | None:
        path = None if self.held_out is None else self.held_out / "ablation.json"
        if path is None or not path.exists():
            return None
        return next(a for a in json.loads(path.read_text())["ablations"] if a["name"].startswith("band"))


def read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def bands_at(k: int) -> list[Band]:
    last = f"L{k}-31"
    learned = f"mlp_band_lo-hi_{last}.json"
    rows = [
        Band(
            "percentile p5/p95",
            HERE / "gsm8k_percentile" / "arms" / f"mlp_band_p5-p95_{last}.json",
            BENCH / "benchmarks_percentile" / "arms" / f"mlp_band_p5-p95_{last}.json",
            FIRST / f"baseline_k{k}_p5",
        ),
        Band(
            "general text",
            HERE / f"gsm8k_general_k{k}" / "arms" / learned,
            BENCH / f"benchmarks_general_k{k}_lambda2" / "arms" / learned,
            FIRST / f"ablation_k{k}_lambda2",
        ),
        Band(
            "general text, seed 1",
            HERE / f"gsm8k_general_k{k}_seed1" / "arms" / learned,
            BENCH / f"benchmarks_general_k{k}_lambda2_seed1" / "arms" / learned,
            SEEDS / f"ablation_k{k}_seed1",
        ),
        Band(
            "general + benchmark text with gold answers",
            HERE / f"gsm8k_bench_k{k}" / "arms" / learned,
            BENCH / f"benchmarks_bench_k{k}_lambda2" / "arms" / learned,
            BENCH / f"ablation_bench_k{k}_lambda2",
        ),
    ]
    fits = [("model", "GSM8K, model replies"), ("gold", "GSM8K, gold answers"), ("mix", "general + GSM8K model replies")]
    if k == 0:
        fits.insert(1, ("model_k0_seed1", "GSM8K, model replies, seed 1"))
    for fit, label in fits:
        name = fit if fit.endswith("seed1") else f"{fit}_k{k}"
        rows.append(
            Band(
                label,
                HERE / f"gsm8k_{name}" / "arms" / learned,
                HERE / f"mc_{name}" / "arms" / learned,
                HERE / f"ablation_{name}",
            )
        )
    return rows


def cell(change: dict) -> str:
    text = f"{change['change']:+.1f} ± {1.96 * change['sem']:.1f}"
    return f"**{text}**" if abs(change["change"]) > 1.96 * change["sem"] else text


def mc_cells(record: dict | None) -> list[str]:
    if record is None:
        return ["not run"] * (len(MULTIPLE_CHOICE) + 1)
    changes = [record["benchmarks"][b]["changes"]["acc"] for b in MULTIPLE_CHOICE]
    return [cell(c) for c in changes] + [f"{sum(c['change'] for c in changes) / len(changes):+.1f}"]


def gsm8k_cells(record: dict | None) -> list[str]:
    if record is None:
        return ["not run"] * 2
    changes = record["benchmarks"]["gsm8k"]["changes"]
    return [cell(changes["flexible"]), cell(changes["strict"])]


def held_out_cells(band: dict | None) -> list[str]:
    if band is None:
        return ["", ""]
    return [f"{1 - band['ablated_fraction']:.3f}", f"{band['kl_per_position']:.3f}"]


def table(k: int) -> list[str]:
    head = [
        "band",
        "active (general)",
        "KL (general)",
        "gsm8k flexible",
        "gsm8k strict",
        *MULTIPLE_CHOICE,
        "mean of multiple choice",
    ]
    lines = [f"### Layers {k} to 31", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for band in bands_at(k):
        cells = held_out_cells(band.held_out_band()) + gsm8k_cells(read(band.gsm8k)) + mc_cells(read(band.mc))
        lines.append(f"| {band.label} | " + " | ".join(cells) + " |")
    return lines + [""]


def intact_line() -> str:
    intact = read(HERE / "gsm8k_percentile" / "intact.json")
    if intact is None:
        return "Intact GSM8K: not run."
    items = intact["benchmarks"]["gsm8k"]["items"]
    scores = {m: 100 * bits.count("1") / len(bits) for m, bits in items.items()}
    return "Intact GSM8K (500 items): " + ", ".join(f"{m} {v:.1f}" for m, v in scores.items()) + "."


def replies_lines() -> list[str]:
    lines = ["| replies | items | reply tokens | correct share |", "|---|---|---|---|"]
    for source in ("model", "gold"):
        s = read(HERE / f"replies_gsm8k_{source}" / "replies_summary.json")
        if s is not None:
            lines.append(f"| {source} | {s['items']} | {s['reply_tokens']} | {s['correct_share']:.3f} |")
    return lines + [""]


def main():
    lines = [*replies_lines(), intact_line(), "", "Change against intact, in points, ±1.96 x paired SEM. Bold: significant.", ""]
    for k in (0, 24):
        lines += table(k)
    text = "\n".join(lines)
    (HERE / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
