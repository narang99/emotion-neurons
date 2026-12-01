"""Bands fitted on one task's own replies, scored on every task's held-out replies. CPU, seconds.

    python experiments/goodfire-learned-own-replies/compare_own.py

- Rows: bands, by the text they were fitted on. Columns:
  - active share and KL per position on the general held-out text (`ablation.json` of each band);
  - KL per reply token on the held-out reply sets (`reply_set_kl/reply_set_kl.json`):
    refusal val (64 replies), UltraChat test_sft past the training rows (200), GSM8K test (200);
  - KL per reply token on the band's own training replies, over the last 50 steps (`training.json`), where it has one;
  - refusal rate on the 32 harmful val prompts, layers k to 31 ablated (`refusal_rate`).
- Writes results.md next to this script and prints it.
"""

import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent
EXPERIMENTS = HERE.parent
FIRST = EXPERIMENTS / "goodfire-learned-thresholds"
GSM8K = EXPERIMENTS / "goodfire-learned-gsm8k-replies"
REFUSAL = EXPERIMENTS / "goodfire-learned-refusal-text"
SETS = ["refusal_val", "chat_heldout", "gsm8k_test"]
LAST_STEPS = 50
N_HARMFUL = 32


def read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def bands_at(k: int) -> list[tuple[str, str, Path, Path | None, str]]:
    """(label, name in reply_set_kl, held-out general score dir, training dir of a fit on replies alone or None,
    key in a refusal_rate run).

    - A mixed fit's training steps also hold general text, so their KL is not a KL on replies.
    - Refusal: bands fitted here are in this folder's refusal_rate; the others in goodfire-learned-refusal-text's.
    """
    return [
        ("percentile p5/p95", f"p5_p95_k{k}", FIRST / f"baseline_k{k}_p5", None, "p5_p95"),
        ("general text", f"general_k{k}", FIRST / f"ablation_k{k}_lambda2", None, f"general_k{k}"),
        ("GSM8K replies", f"gsm8k_k{k}", GSM8K / f"ablation_model_k{k}", GSM8K / f"train_model_k{k}", f"gsm8k_k{k}"),
        ("refusal replies", f"refusal_k{k}", HERE / f"ablation_refusal_k{k}", HERE / f"train_refusal_k{k}", f"refusal_k{k}"),
        ("chat replies", f"chat_k{k}", HERE / f"ablation_chat_k{k}", HERE / f"train_chat_k{k}", f"chat_k{k}"),
        ("general + GSM8K replies", f"general_gsm8k_k{k}", GSM8K / f"ablation_mix_k{k}", None, ""),
        ("general + refusal replies (29%)", f"general_refusal30_k{k}", REFUSAL / f"ablation_mix30_k{k}", None, f"mix30_k{k}"),
    ]


def general_cells(path: Path) -> list[str]:
    score = read(path / "ablation.json")
    if score is None:
        return ["", ""]
    band = next(a for a in score["ablations"] if a["name"].startswith("band"))
    return [f"{1 - band['ablated_fraction']:.3f}", f"{band['kl_per_position']:.3f}"]


def training_kl(train: Path | None) -> str:
    record = None if train is None else read(train / "training.json")
    if record is None:
        return ""
    return f"{mean(s['kl'] for s in record['steps'][-LAST_STEPS:]):.3f}"


def refusal_cell(key: str, k: int) -> str:
    for run in (HERE / "refusal_rate", REFUSAL / "refusal_rate"):
        rates = (read(run / "results.json") or {}).get("rates", {})
        if f"{key}/start{k}" in rates:
            return f"{round(rates[f'{key}/start{k}']['harmful'] * N_HARMFUL)}/{N_HARMFUL}"
    return ""


def table(k: int, kl: dict) -> list[str]:
    head = [
        "fitted on",
        "active (general)",
        "KL (general)",
        *[f"KL {s}" for s in SETS],
        "KL own training replies",
        "harmful refused",
    ]
    lines = [f"### Layers {k} to 31", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, name, held_out, train, refusal_key in bands_at(k):
        sets = kl.get(name, {})
        cells = general_cells(held_out) + [f"{sets[s]['kl']:.3f}" if s in sets else "" for s in SETS]
        cells += [training_kl(train), refusal_cell(refusal_key, k)]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def main():
    kl = read(HERE / "reply_set_kl" / "reply_set_kl.json")["bands"]
    intact = read(HERE / "refusal_rate" / "results.json")["rates"]["intact"]["harmful"]
    lines = [f"Intact: harmful refused {round(intact * N_HARMFUL)}/{N_HARMFUL}.", ""]
    for k in (0, 24):
        lines += table(k, kl)
    text = "\n".join(lines)
    (HERE / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
