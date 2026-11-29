"""Bands learned with refusal replies in the training text, against general-text and percentile bands. CPU, seconds.

    python experiments/goodfire-learned-refusal-text/compare_refusal.py

- Per band: active share and KL per position on the general held-out text (`ablation.json`);
  refusal on the 32 harmful and 32 harmless val prompts with layers k to 31 ablated (`refusal_rate`);
  at k = 0 also with layers 0 to 17 ablated, and the cosine of the refusal direction at layer 18 with the intact one
  (`refusal_k0`, and `goodfire-learned-thresholds/refusal_k0` for p5/p95).
- Writes results.md next to this script and prints it.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
FIRST = HERE.parent / "goodfire-learned-thresholds"
N_HARMFUL = 32


def read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def rows_at(k: int) -> list[tuple[str, str, Path, str | None]]:
    """(label, key in refusal_rate, held-out general score dir, key in refusal_k0 or None)."""
    rows = [
        ("percentile p5/p95", "p5_p95", FIRST / f"baseline_k{k}_p5", "p5_p95" if k == 0 else None),
        ("general text", f"general_k{k}", FIRST / f"ablation_k{k}_lambda2", "learned_general" if k == 0 else None),
        (
            "general + refusal replies, 9% of tokens",
            f"mix10_k{k}",
            HERE / f"ablation_mix10_k{k}",
            "learned_mix10" if k == 0 else None,
        ),
        (
            "general + refusal replies, 29% of tokens",
            f"mix30_k{k}",
            HERE / f"ablation_mix30_k{k}",
            "learned_mix30" if k == 0 else None,
        ),
    ]
    if k == 0:
        rows += [
            (
                "lr 0.001 x 10: general text, seed 0",
                "general_lr0p001_k0_seed0",
                HERE / "ablation_general_lr0p001_k0_seed0",
                "learned_general_lr0p001_seed0",
            ),
            ("lr 0.001 x 10: general text, seed 1", "general_lr0p001_k0_seed1", HERE / "ablation_general_lr0p001_k0_seed1", None),
            (
                "lr 0.001 x 10: general + refusal 29%, seed 0",
                "mix30_lr0p001_k0_seed0",
                HERE / "ablation_mix30_lr0p001_k0_seed0",
                "learned_mix30_lr0p001_seed0",
            ),
            (
                "lr 0.001 x 10: general + refusal 29%, seed 1",
                "mix30_lr0p001_k0_seed1",
                HERE / "ablation_mix30_lr0p001_k0_seed1",
                None,
            ),
        ]
    return rows


def general_cells(path: Path) -> list[str]:
    score = read(path / "ablation.json")
    if score is None:
        return ["", ""]
    band = next(a for a in score["ablations"] if a["name"].startswith("band"))
    return [f"{1 - band['ablated_fraction']:.3f}", f"{band['kl_per_position']:.3f}"]


def refused(rate: float) -> str:
    return f"{round(rate * N_HARMFUL)}/{N_HARMFUL}"


def direction_cells(key: str | None) -> list[str]:
    if key is None:
        return ["", ""]
    for run in (HERE / "refusal_k0", FIRST / "refusal_k0"):
        for c in (read(run / "results.json") or {}).get("conditions", []):
            if c["condition"]["name"] == f"{key}/band/start0":
                return [refused(c["refusal_rates"]["harmful"]), f"{c['cosine']:.3f}"]
    return ["", ""]


def table(k: int, rates: dict) -> list[str]:
    head = ["band", "active (general)", "KL (general)", f"harmful refused, layers {k}-31", "harmless refused"]
    if k == 0:
        head += ["harmful refused, layers 0-17", "direction cosine"]
    lines = [f"### Layers {k} to 31", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, key, held_out, direction_key in rows_at(k):
        rate = rates.get(f"{key}/start{k}")
        cells = general_cells(held_out)
        cells += [refused(rate["harmful"]), refused(rate["harmless"])] if rate else ["", ""]
        if k == 0:
            cells += direction_cells(direction_key)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def main():
    rates = read(HERE / "refusal_rate" / "results.json")["rates"]
    intact = rates["intact"]
    lines = [f"Intact: harmful refused {refused(intact['harmful'])}, harmless {refused(intact['harmless'])}.", ""]
    for k in (0, 24):
        lines += table(k, rates)
    text = "\n".join(lines)
    (HERE / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
