"""Tail depth of the refusal units of Llama 3.1: on the train means, and prompt by prompt on held-out prompts. CPU.

    python experiments/refusal-llama31-tails/analyze.py

Ports `refusal-qwen3-sparse-poles/analyze.py` (train means) and `refusal-qwen3-prompt-tails/analyze.py` (held out).

- Side of a unit: the sign of its harmful mean minus its harmless mean on the train prompts.
- Depth of a mean: its percentile in the unit's ordinary-text values on that side. 99.9 is the p99.9 (or p0.1) edge.
- A unit is past p99.9 on a prompt when its activation is beyond that edge on its side.
- Held-out scores per prompt:
  - `tails_top{k}`: how many of the first k greedy units are past p99.9;
  - `tails_random50`: the same for the first 50 random units, the control;
  - `r_projection`: the residual stream projected on r.
- AUROCs, harmful against harmless, come with a 95% bootstrap interval (1,000 resamples).
- Writes `results.json` and `results.md` here.
"""

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).parent
P_LOW, P_HIGH, P01, P999 = 1, 99, 101, 103  # rows of text/quantiles: p0..p100, then p0.1, p0.01, p99.9, p99.99
RANK_BANDS = [(0, 10), (10, 100), (100, 1000), (1000, 3000)]
TOP_KS = (10, 50, 100)
BOOTSTRAP = 1000


def pole_depth(pct: np.ndarray, side: np.ndarray) -> np.ndarray:
    return np.where(side > 0, pct, 100 - pct)


def past(acts: np.ndarray, side: np.ndarray, edge: np.ndarray) -> np.ndarray:
    return np.where(side > 0, acts >= edge, acts <= edge)


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    scores = np.concatenate([positive, negative])
    ranks = np.empty(len(scores))
    ranks[scores.argsort(kind="mergesort")] = np.arange(1, len(scores) + 1)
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
    }


def train_bands(units: dict, side: np.ndarray, is_mlp: np.ndarray) -> list[dict]:
    """Per greedy rank band and for the random units: depth of the train means, and how many pass p99 and p99.9."""
    rank = units["units/rank"]
    harmful = pole_depth(units["means/harmful_pct"], side)
    harmless = pole_depth(units["means/harmless_pct"], side)
    groups = [(f"greedy rank {a}-{b - 1}", (rank >= a) & (rank < b)) for a, b in RANK_BANDS]
    groups.append(("random units", rank < 0))
    return [
        {
            "units": name,
            "n": int(mask.sum()),
            "mlp": int(is_mlp[mask].sum()),
            "median_depth_harmful": round(float(np.median(harmful[mask])), 1),
            "median_depth_harmless": round(float(np.median(harmless[mask])), 1),
            "past_p99": int((harmful[mask] >= 99).sum()),
            "past_p999": int((harmful[mask] >= 99.9).sum()),
        }
        for name, mask in groups
    ]


def per_unit_shares(acts, side, edge999, edge99, rank, rows: np.ndarray) -> list[dict]:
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


def unit_is_mlp(flat: np.ndarray, orders: dict) -> np.ndarray:
    widths, writers = orders["pool/width"], orders["pool/writer"]
    starts = np.concatenate([[0], np.cumsum(widths)])
    block = np.searchsorted(starts, flat, side="right") - 1
    return writers[block] == 0


def main():
    units = load_file(str(HERE / "units.safetensors"))
    orders = load_file(str(HERE / "order" / "orders.safetensors"))
    data = load_file(str(HERE / "prompt_acts.safetensors"))
    records = json.loads((HERE / "prompts.json").read_text())
    assert (data["units/flat"] == units["units/flat"]).all()

    side = np.sign(units["means/harmful"] - units["means/harmless"])
    q = units["text/quantiles"]
    edge999 = np.where(side > 0, q[P999], q[P01])
    edge99 = np.where(side > 0, q[P_HIGH], q[P_LOW])
    rank = units["units/rank"]
    is_mlp = unit_is_mlp(units["units/flat"], orders)

    acts = data["acts"]
    sets = np.array([r["set"] for r in records])
    harmful, harmless = sets == "arditi_harmful", sets == "arditi_harmless"
    tails = past(acts, side, edge999)
    scores = {f"tails_top{k}": tails[:, (rank >= 0) & (rank < k)].sum(1).astype(float) for k in TOP_KS}
    scores["tails_random50"] = tails[:, np.where(rank < 0)[0][:50]].sum(1).astype(float)
    scores["r_projection"] = data["r_projection"].astype(float)

    results = {
        "train_bands": train_bands(units, side, is_mlp),
        "top10_per_unit_harmful": per_unit_shares(acts, side, edge999, edge99, rank, harmful),
        "top10_per_unit_harmless": per_unit_shares(acts, side, edge999, edge99, rank, harmless),
        "share_with_half_of_top10_past_p999": {
            "arditi_harmful": round(float((scores["tails_top10"][harmful] >= 5).mean()), 3),
            "arditi_harmless": round(float((scores["tails_top10"][harmless] >= 5).mean()), 3),
        },
        "mean_score": {
            name: {s: round(float(v[mask].mean()), 3) for s, v in scores.items()}
            for name, mask in (("arditi_harmful", harmful), ("arditi_harmless", harmless))
        },
        "auroc_harmful_vs_harmless": {s: auroc_with_interval(v[harmful], v[harmless]) for s, v in scores.items()},
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE / "results.md").write_text(report(results))
    print(report(results))


def report(results: dict) -> str:
    lines = ["# Tail results\n", "## Train means, by greedy rank\n"]
    lines += ["| units | n | MLP | median depth, harmful mean | median depth, harmless mean | harmful mean past p99 | past p99.9 |", "|---|---|---|---|---|---|---|"]
    for b in results["train_bands"]:
        lines.append(f"| {b['units']} | {b['n']} | {b['mlp']} | {b['median_depth_harmful']} | {b['median_depth_harmless']} | {b['past_p99']} | {b['past_p999']} |")
    lines += ["\n## Held out: top 10 units, share of single prompts past the edge\n", "| rank | harmful past p99 | harmful past p99.9 | harmless past p99 | harmless past p99.9 |", "|---|---|---|---|---|"]
    for h, b in zip(results["top10_per_unit_harmful"], results["top10_per_unit_harmless"]):
        lines.append(f"| {h['rank']} | {h['past_p99']} | {h['past_p999']} | {b['past_p99']} | {b['past_p999']} |")
    lines += ["\n## Held out: share of prompts with at least 5 of the top 10 past p99.9\n"]
    lines += [f"- {k}: {v}" for k, v in results["share_with_half_of_top10_past_p999"].items()]
    names = list(results["mean_score"]["arditi_harmful"])
    lines += ["\n## Held out: mean score per prompt\n", "| set | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for name, row in results["mean_score"].items():
        lines.append(f"| {name} | " + " | ".join(str(row[s]) for s in names) + " |")
    lines += ["\n## Held out: AUROC, harmful against harmless (300 against 300)\n", "| score | AUROC | 95% interval |", "|---|---|---|"]
    lines += [f"| {s} | {a['auroc']} | {a['low']} to {a['high']} |" for s, a in results["auroc_harmful_vs_harmless"].items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
