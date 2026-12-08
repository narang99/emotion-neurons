"""Tail depth of the hydra backup units, per round, clamped and intact. CPU.

    uv run python experiments/refusal-qwen3-backup-tails/analyze.py

- Side of a unit: the sign of its harmful-minus-harmless shift on the train prompts when it was picked.
  - backups: the shift recorded in `refusal-qwen3-hydra-heldout/rounds.json` (measured under that round's clamp);
  - top10: the train means of `refusal-qwen3-sparse-poles`;
  - random units have no picking shift; their side is the sign of the held-out harmful-minus-harmless mean, intact.
- Past a cut (p99.9, p99, p97): beyond that edge of ordinary text on the unit's side (p0.1, p1, p3 for a negative side).
- Per round k, for the 10 backups of round k:
  - `mean_past`: how many of the 10 have their harmful-prompt mean past p99.9 (the measure of Finding 1);
  - `prompt_share`: the median over the 10 units of the share of single harmful prompts past p99.9;
  - both under the clamp of round k, and intact; and the harmless share under the clamp.
- Random units under the same clamp give the control. Writes `results.json` and `results.md` here.
"""

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).parent
HYDRA = HERE.parent / "refusal-qwen3-hydra-heldout"
SPARSE_POLES = HERE.parent / "refusal-qwen3-sparse-poles"
CUTS = {"p99.9": (101, 103), "p99": (1, 99), "p97": (3, 97)}
"""Rows of the text quantile grid: p0 to p100, then p0.1, p0.01, p99.9, p99.99. A cut is (low edge, high edge)."""


def sides(data: dict) -> np.ndarray:
    flat, group = data["units/flat"], data["units/group"]
    side = np.zeros(len(flat))
    poles = load_file(str(SPARSE_POLES / "units.safetensors"))
    pole_side = dict(zip(poles["units/flat"].tolist(), np.sign(poles["means/harmful"] - poles["means/harmless"]).tolist()))
    backup_side = {u["flat"]: np.sign(u["shift"]) for r in json.loads((HYDRA / "rounds.json").read_text())["rounds"] for u in r["added"]}
    harmful = data["prompts/is_harmful"]
    intact = data["acts/intact"]
    held_out_side = np.sign(intact[harmful].mean(0) - intact[~harmful].mean(0))
    for i, (unit, g) in enumerate(zip(flat.tolist(), group.tolist())):
        side[i] = pole_side[unit] if g == 0 else backup_side[unit] if g == 1 else held_out_side[i]
    return side


def past(acts: np.ndarray, side: np.ndarray, edge: np.ndarray) -> np.ndarray:
    return np.where(side > 0, acts >= edge, acts <= edge)


def unit_summary(acts, harmful, side, edge, cols) -> dict:
    tails = past(acts[:, cols], side[cols], edge[cols])
    means = acts[harmful][:, cols].mean(0)
    return {
        "mean_past": int(past(means, side[cols], edge[cols]).sum()),
        "n_units": len(cols),
        "prompt_share": round(float(np.median(tails[harmful].mean(0))), 3),
        "harmless_share": round(float(np.median(tails[~harmful].mean(0))), 3),
    }


def cut_results(data: dict, side: np.ndarray, low: int, high: int) -> dict:
    q = data["text/quantiles"]
    edge = np.where(side > 0, q[high], q[low])
    harmful = data["prompts/is_harmful"].astype(bool)
    group, round_of = data["units/group"], data["units/round"]
    random_cols = np.where(group == 2)[0]
    table = []
    for k in sorted({int(r) for r in round_of if r >= 0}):
        cols = np.where((group == 1) & (round_of == k))[0]
        clamped = data[f"acts/round_{k:02d}"]
        table.append(
            {
                "round": k,
                "clamped_units": 10 * (k + 1),
                "backup_clamped": unit_summary(clamped, harmful, side, edge, cols),
                "backup_intact": unit_summary(data["acts/intact"], harmful, side, edge, cols),
                "random_clamped": unit_summary(clamped, harmful, side, edge, random_cols),
            }
        )
    return {"top10_intact": unit_summary(data["acts/intact"], harmful, side, edge, np.where(group == 0)[0]), "rounds": table}


def main():
    data = load_file(str(HERE / "backup_acts.safetensors"))
    side = sides(data)
    results = {cut: cut_results(data, side, low, high) for cut, (low, high) in CUTS.items()}
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    text = "# Results\n\n" + "\n".join(report(cut, r) for cut, r in results.items())
    (HERE / "results.md").write_text(text)
    print(text)


def report(cut: str, results: dict) -> str:
    t = results["top10_intact"]
    lines = [
        f"## Cut {cut}\n",
        f"Top 10, intact: {t['mean_past']}/10 means past {cut}; median share of harmful prompts past {cut} {t['prompt_share']}, harmless {t['harmless_share']}.\n",
        f"| round | clamped | backups: means past {cut}, clamped | backups: prompt share, clamped | backups: means past {cut}, intact | backups: prompt share, intact | backups: harmless share, clamped | random 300: means past {cut}, clamped | random: prompt share, clamped |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results["rounds"]:
        b, i, z = r["backup_clamped"], r["backup_intact"], r["random_clamped"]
        lines.append(
            f"| {r['round']} | {r['clamped_units']} | {b['mean_past']}/10 | {b['prompt_share']} | {i['mean_past']}/10 | {i['prompt_share']} | {b['harmless_share']} | {z['mean_past']}/{z['n_units']} | {z['prompt_share']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
