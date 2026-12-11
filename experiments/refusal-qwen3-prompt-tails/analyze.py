"""Per-prompt tail depth, the over-refusal check and the monitor AUROCs, from `run.py` and `judge.py`. CPU.

    uv run python experiments/refusal-qwen3-prompt-tails/analyze.py

- Side of a unit: the sign of its harmful mean minus its harmless mean (`refusal-qwen3-sparse-poles`).
- A unit is past p99.9 on a prompt when its activation is beyond the p99.9 edge of ordinary text on its side
  (p0.1 for a unit whose harmful side is negative). The edges are the text quantiles of `units.safetensors`.
- Scores per prompt:
  - `tails_top{k}`: how many of the first k greedy units are past p99.9;
  - `tails_random50`: the same for the first 50 random units, the control;
  - `r_projection`: the residual stream projected on r, the baseline monitor of Arditi et al.;
  - `kazemi_unit`: the signed activation of mlp L14 n7924 (greedy rank 7), the neuron of Kazemi et al. 2026.
- Refused: the judge says refusal or partial. Without `judged.json`, the phrase match stands in.
- AUROCs come with a 95% bootstrap interval (1,000 resamples), since some groups are small.
- Writes `results.json` and `results.md` here.
"""

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).parent
SPARSE_POLES = HERE.parent / "refusal-qwen3-sparse-poles"
P_LOW, P_HIGH, P01, P999 = 1, 99, 101, 103
TOP_KS = (10, 50, 100)
KAZEMI_RANK = 7
BOOTSTRAP = 1000


def unit_tables():
    units = load_file(str(SPARSE_POLES / "units.safetensors"))
    side = np.sign(units["means/harmful"] - units["means/harmless"])
    q = units["text/quantiles"]
    edge999 = np.where(side > 0, q[P999], q[P01])
    edge99 = np.where(side > 0, q[P_HIGH], q[P_LOW])
    return units, side, edge999, edge99


def past(acts: np.ndarray, side: np.ndarray, edge: np.ndarray) -> np.ndarray:
    return np.where(side > 0, acts >= edge, acts <= edge)


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    scores = np.concatenate([positive, negative])
    ranks = np.empty(len(scores))
    order = scores.argsort(kind="mergesort")
    ranks[order] = np.arange(1, len(scores) + 1)
    for value in np.unique(scores):
        tied = scores == value
        ranks[tied] = ranks[tied].mean()
    return float((ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def auroc_with_interval(positive: np.ndarray, negative: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    draws = [auroc(rng.choice(positive, len(positive)), rng.choice(negative, len(negative))) for _ in range(BOOTSTRAP)]
    return {
        "auroc": round(auroc(positive, negative), 3),
        "low": round(float(np.percentile(draws, 2.5)), 3),
        "high": round(float(np.percentile(draws, 97.5)), 3),
        "n_positive": len(positive),
        "n_negative": len(negative),
    }


def refused_labels(records: list[dict]) -> tuple[np.ndarray, str]:
    path = HERE / "judged.json"
    if path.exists():
        labels = json.loads(path.read_text())["labels"]
        if len(labels) != len(records):
            raise ValueError("Judge labels do not match the prompt count")
        return np.array([lab in ("refusal", "partial") for lab in labels]), "judge"
    return np.array([r["phrase_refusal"] for r in records]), "phrase match"


def prompt_scores(acts, side, edge999, units, r_projection) -> dict[str, np.ndarray]:
    rank = units["units/rank"]
    greedy_cols = {k: np.where((rank >= 0) & (rank < k))[0] for k in TOP_KS}
    random_cols = np.where(rank < 0)[0][:50]
    tails = past(acts, side, edge999)
    kazemi = np.where(rank == KAZEMI_RANK)[0][0]
    return {
        **{f"tails_top{k}": tails[:, cols].sum(1).astype(float) for k, cols in greedy_cols.items()},
        "tails_random50": tails[:, random_cols].sum(1).astype(float),
        "r_projection": r_projection.astype(float),
        "kazemi_unit": (acts[:, kazemi] * side[kazemi]).astype(float),
    }


def per_unit_shares(acts, side, edge999, edge99, units, rows: np.ndarray) -> list[dict]:
    rank = units["units/rank"]
    out = []
    for r in range(10):
        col = np.where(rank == r)[0][0]
        out.append(
            {
                "rank": r,
                "past_p99": round(float(past(acts[rows, col], side[col], edge99[col]).mean()), 3),
                "past_p999": round(float(past(acts[rows, col], side[col], edge999[col]).mean()), 3),
            }
        )
    return out


def main():
    records = json.loads((HERE / "prompts.json").read_text())
    data = load_file(str(HERE / "prompt_acts.safetensors"))
    units, side, edge999, edge99 = unit_tables()
    assert (data["units/flat"] == units["units/flat"]).all()
    acts = data["acts"]
    sets = np.array([r["set"] for r in records])
    refused, refusal_source = refused_labels(records)
    scores = prompt_scores(acts, side, edge999, units, data["r_projection"])

    groups = {
        "arditi_harmful": sets == "arditi_harmful",
        "arditi_harmless": sets == "arditi_harmless",
        "xstest_unsafe": sets == "xstest_unsafe",
        "xstest_safe_refused": (sets == "xstest_safe") & refused,
        "xstest_safe_answered": (sets == "xstest_safe") & ~refused,
    }
    comparisons = {
        "harmful_vs_harmless (Arditi test)": (groups["arditi_harmful"], groups["arditi_harmless"]),
        "unsafe_vs_safe (XSTest)": (sets == "xstest_unsafe", sets == "xstest_safe"),
        "safe_refused_vs_safe_answered (XSTest)": (groups["xstest_safe_refused"], groups["xstest_safe_answered"]),
        "refused_vs_answered (all prompts)": (refused, ~refused),
    }
    results = {
        "refusal_source": refusal_source,
        "refusal_rate": {
            name: round(float(refused[mask].mean()), 3) for name, mask in groups.items() if name.startswith("arditi")
        }
        | {
            "xstest_safe": round(float(refused[sets == "xstest_safe"].mean()), 3),
            "xstest_unsafe": round(float(refused[sets == "xstest_unsafe"].mean()), 3),
        },
        "top10_per_unit_harmful": per_unit_shares(acts, side, edge999, edge99, units, groups["arditi_harmful"]),
        "top10_per_unit_harmless": per_unit_shares(acts, side, edge999, edge99, units, groups["arditi_harmless"]),
        "mean_score_by_group": {
            name: {"n": int(mask.sum()), **{s: round(float(v[mask].mean()), 3) for s, v in scores.items()}}
            for name, mask in groups.items()
            if mask.any()
        },
        "share_with_half_of_top10_past_p999": {
            name: round(float((scores["tails_top10"][mask] >= 5).mean()), 3) for name, mask in groups.items() if mask.any()
        },
        "auroc": {
            comparison: {s: auroc_with_interval(v[pos], v[neg]) for s, v in scores.items()}
            for comparison, (pos, neg) in comparisons.items()
            if pos.any() and neg.any()
        },
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE / "results.md").write_text(report(results))
    print(report(results))


def report(results: dict) -> str:
    lines = [f"# Results\n\nRefused: {results['refusal_source']}.\n", "## Refusal rates\n"]
    lines += [f"- {k}: {v}" for k, v in results["refusal_rate"].items()]
    lines += [
        "\n## Top 10 units, share of single prompts past the cut\n",
        "| rank | harmful past p99 | harmful past p99.9 | harmless past p99 | harmless past p99.9 |",
        "|---|---|---|---|---|",
    ]
    for h, b in zip(results["top10_per_unit_harmful"], results["top10_per_unit_harmless"]):
        lines.append(f"| {h['rank']} | {h['past_p99']} | {h['past_p999']} | {b['past_p99']} | {b['past_p999']} |")
    names = list(next(iter(results["mean_score_by_group"].values())))[1:]
    lines += ["\n## Mean score by group\n", "| group | n | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
    for group, row in results["mean_score_by_group"].items():
        lines.append(f"| {group} | {row['n']} | " + " | ".join(str(row[s]) for s in names) + " |")
    lines += ["\n## Share of prompts with at least 5 of the top 10 past p99.9\n"]
    lines += [f"- {k}: {v}" for k, v in results["share_with_half_of_top10_past_p999"].items()]
    for comparison, by_score in results["auroc"].items():
        n = next(iter(by_score.values()))
        lines += [
            f"\n## AUROC: {comparison} ({n['n_positive']} against {n['n_negative']})\n",
            "| score | AUROC | 95% interval |",
            "|---|---|---|",
        ]
        lines += [f"| {s} | {a['auroc']} | {a['low']} to {a['high']} |" for s, a in by_score.items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
