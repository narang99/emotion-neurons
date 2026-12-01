"""How the learned thresholds change across random choices of the training run (issue #59). CPU, seconds.

    python experiments/goodfire-learned-thresholds-seeds/compare_seeds.py

- Groups (see README): A batch order and B text at layers 24 to 31; C batch order and D text at all 32 layers.
  - Seed 0 on the 105k slice is the existing run of `goodfire-learned-thresholds`, shared by both groups of its depth.
- Frontier spread: the standard deviation and min to max of active share, KL and loss change on held-out text.
  - KL spread is also given in units of the gap to p3/p97: KL of p3/p97 minus KL of the seed-0 band, at the same layers.
- Per neuron: the offsets `d_lo = (lo - p5) / w`, `d_hi = (hi - p95) / w`, with `w = p95 - p5`, and their standard
  deviation across the runs of a group (sample standard deviation).
  - Per layer: the median and 90th percentile of that spread, and the mean pairwise Pearson and Spearman correlation.
  - Unstable: a spread of `d_lo` or `d_hi` above `UNSTABLE`.
- Writes stability.json next to this script and prints the tables.
"""

import itertools
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).parent
FIRST = HERE.parent / "goodfire-learned-thresholds"
UNSTABLE = 0.1
LISTED = 50
"""How many of the most unstable neurons are listed per group, with their offsets in every run."""


SEARCH = [HERE, FIRST]
"""Folders that hold the runs, searched in order. Seed 0 of most settings is a run of `goodfire-learned-thresholds`.
Later experiments (lr, schedule) put their own folder first and reuse the functions below."""


GROUPS = {
    "A: batch order, layers 24 to 31": ["k24_lambda2", "k24_seed1", "k24_seed2", "k24_seed3", "k24_seed4"],
    "B: text, layers 24 to 31": ["k24_lambda2", "k24_text305k", "k24_text505k"],
    "C: batch order, layers 0 to 31": ["k0_lambda2", "k0_seed1", "k0_seed2"],
    "D: text, layers 0 to 31": ["k0_lambda2", "k0_text305k", "k0_text505k"],
}
SWEEP = {
    "lambda 0.5": ["k24_lambda0p5", "k24_lambda0p5_seed1", "k24_lambda0p5_seed2"],
    "lambda 1": ["k24_lambda1", "k24_lambda1_seed1", "k24_lambda1_seed2"],
    "lambda 2": ["k24_lambda2", "k24_seed1", "k24_seed2"],
    "lambda 4": ["k24_lambda4", "k24_lambda4_seed1", "k24_lambda4_seed2"],
    "lambda 8": ["k24_lambda8", "k24_lambda8_seed1", "k24_lambda8_seed2"],
    "lambda 2, lr 0.003": ["k24_lambda2_lr0p003", "k24_lambda2_lr0p003_seed1", "k24_lambda2_lr0p003_seed2"],
    "lambda 2, lr 0.003, 3 epochs": [f"k24_lambda2_lr0p003_epochs3_seed{s}" for s in range(3)],
}
"""Batch-order seeds 0 to 2 at layers 24 to 31, per `lambda` (and one lower lr): how stability changes with the KL pressure."""
SIGNAL_RATIO = 2.0
"""A neuron carries signal if its mean offset is this many seed spreads away from its layer's median offset."""
TOP_DEVIATING = 0.05
P3_BASELINE = {"k24": FIRST / "baseline_k24_p3", "k0": FIRST / "baseline_k0_p3"}


def depth_of(run: str) -> str:
    return run.split("_")[0]


def paths(run: str) -> tuple[Path, Path]:
    folder = next((f for f in SEARCH if (f / f"train_{run}").exists()), None)
    assert folder is not None, f"no train_{run} in {SEARCH}"
    return folder / f"train_{run}", folder / f"ablation_{run}"


def band_score(ablation_dir: Path) -> dict[str, float]:
    ablations = json.loads((ablation_dir / "ablation.json").read_text())["ablations"]
    band = next(a for a in ablations if a["name"].startswith("band"))
    return {"active": 1 - band["ablated_fraction"], "kl": band["kl_per_position"], "loss_change": band["loss_change"]}


def offsets(train_dir: Path) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """(d_lo, d_hi) as [layer, neuron], in units of each neuron's start width, and the layer numbers."""
    t = load_file(str(train_dir / "thresholds.safetensors"))
    width = (t["start_hi"] - t["start_lo"]).clamp(min=1e-6)  # learned_bands.MIN_WIDTH
    return (t["lo"] - t["start_lo"]) / width, (t["hi"] - t["start_hi"]) / width, t["layers"].tolist()


def spread(values: list[float]) -> dict[str, float]:
    v = torch.tensor(values, dtype=torch.float64)
    return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}


def ranks(x: torch.Tensor) -> torch.Tensor:
    return x.argsort().argsort().double()


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double() - a.double().mean(), b.double() - b.double().mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def frontier(runs: list[str]) -> dict:
    scores = {run: band_score(paths(run)[1]) for run in runs}
    gap = band_score(P3_BASELINE[depth_of(runs[0])])["kl"] - scores[runs[0]]["kl"]
    out = {metric: spread([s[metric] for s in scores.values()]) for metric in ("active", "kl", "loss_change")}
    out["kl"]["std_in_gap_units"] = out["kl"]["std"] / gap
    out["kl"]["range_in_gap_units"] = (out["kl"]["max"] - out["kl"]["min"]) / gap
    return {"runs": scores, "gap_to_p3_p97": gap, "spread": out}


def per_layer(name: str, stack: torch.Tensor, layers: list[int]) -> list[dict]:
    """`stack`: one offset tensor per run, [run, layer, neuron]."""
    std = stack.std(dim=0)
    pairs = list(itertools.combinations(range(stack.shape[0]), 2))
    rows = []
    for row, layer in enumerate(layers):
        rows.append(
            {
                "layer": layer,
                f"{name}_std_median": float(std[row].median()),
                f"{name}_std_p90": float(std[row].quantile(0.9)),
                f"{name}_pearson": sum(pearson(stack[i, row], stack[j, row]) for i, j in pairs) / len(pairs),
                f"{name}_spearman": sum(pearson(ranks(stack[i, row]), ranks(stack[j, row])) for i, j in pairs) / len(pairs),
            }
        )
    return rows


def unstable_neurons(runs: list[str], lo: torch.Tensor, hi: torch.Tensor, layers: list[int]) -> dict:
    worst = torch.maximum(lo.std(dim=0), hi.std(dim=0))
    unstable = worst > UNSTABLE
    order = worst.flatten().argsort(descending=True)[:LISTED]
    n_neurons = worst.shape[1]
    listed = [
        {
            "layer": layers[int(i) // n_neurons],
            "neuron": int(i) % n_neurons,
            "spread": float(worst.flatten()[i]),
            "d_lo": {run: float(lo[r].flatten()[i]) for r, run in enumerate(runs)},
            "d_hi": {run: float(hi[r].flatten()[i]) for r, run in enumerate(runs)},
        }
        for i in order
    ]
    return {
        "threshold": UNSTABLE,
        "count": int(unstable.sum()),
        "share": float(unstable.float().mean()),
        "per_layer": {layer: int(unstable[row].sum()) for row, layer in enumerate(layers)},
        "most_unstable": listed,
    }


def signal(stack: torch.Tensor) -> dict[str, float]:
    """The neurons whose move stands out from their layer's typical move, consistently across runs.

    - Signal share: |mean offset - layer median| above `SIGNAL_RATIO` times the neuron's spread across runs.
    - Agreement of the most deviating neurons: the mean pairwise Pearson correlation of the offsets, over the
      `TOP_DEVIATING` share of neurons per layer with the largest |mean offset - layer median|.
    """
    mean, std = stack.mean(0), stack.std(0)
    deviation = (mean - mean.median(dim=1, keepdim=True).values).abs()
    top = deviation > deviation.quantile(1 - TOP_DEVIATING, dim=1, keepdim=True)
    pairs = itertools.combinations(range(stack.shape[0]), 2)
    agreement = [pearson(stack[i][top], stack[j][top]) for i, j in pairs]
    return {
        "signal_share": float((deviation > SIGNAL_RATIO * std).float().mean()),
        "top_deviating_pearson": sum(agreement) / len(agreement),
    }


def neurons(runs: list[str]) -> dict:
    loaded = [offsets(paths(run)[0]) for run in runs]
    layers = loaded[0][2]
    lo = torch.stack([d_lo for d_lo, _, _ in loaded])
    hi = torch.stack([d_hi for _, d_hi, _ in loaded])
    rows = [a | b for a, b in zip(per_layer("d_lo", lo, layers), per_layer("d_hi", hi, layers))]
    summary = {
        "spread_median": float(torch.cat([lo.std(0).flatten(), hi.std(0).flatten()]).median()),
        "move_median": float(torch.cat([lo.mean(0).abs().flatten(), hi.mean(0).abs().flatten()]).median()),
        "pearson_mean": sum(r["d_lo_pearson"] + r["d_hi_pearson"] for r in rows) / (2 * len(rows)),
        "d_lo": signal(lo),
        "d_hi": signal(hi),
    }
    return {"summary": summary, "per_layer": rows, "unstable": unstable_neurons(runs, lo, hi, layers)}


def print_group(name: str, result: dict) -> None:
    f, s = result["frontier"], result["frontier"]["spread"]
    print(f"\n## {name}")
    for run, score in f["runs"].items():
        print(f"  {run:16s} active {score['active']:.4f}  kl {score['kl']:.4f}  loss change {score['loss_change']:+.4f}")
    print(
        f"  kl std {s['kl']['std']:.4f} = {s['kl']['std_in_gap_units']:.3f} gap units (gap {f['gap_to_p3_p97']:.3f}); "
        f"range {s['kl']['range_in_gap_units']:.3f} gap units; active std {s['active']['std']:.4f}"
    )
    u = result["neurons"]["unstable"]
    print(f"  unstable (spread > {u['threshold']}): {u['count']} neurons, {u['share']:.4%}")
    for row in result["neurons"]["per_layer"]:
        print(
            f"  layer {row['layer']:2d}: d_lo std median {row['d_lo_std_median']:.4f} p90 {row['d_lo_std_p90']:.4f} "
            f"pearson {row['d_lo_pearson']:.3f} | d_hi std median {row['d_hi_std_median']:.4f} p90 {row['d_hi_std_p90']:.4f} "
            f"pearson {row['d_hi_pearson']:.3f} | unstable {u['per_layer'][row['layer']]}"
        )


def summary_row(name: str, result: dict) -> str:
    f, n = result["frontier"]["spread"], result["neurons"]["summary"]
    return (
        f"| {name} | {f['active']['mean']:.4f} | {f['kl']['mean']:.4f} | {f['kl']['std_in_gap_units']:.4f} | "
        f"{n['spread_median']:.3f} | {n['move_median']:.3f} | {n['pearson_mean']:.3f} | {n['d_lo']['signal_share']:.3f} | "
        f"{n['d_lo']['top_deviating_pearson']:.3f} | {result['neurons']['unstable']['share']:.3f} |"
    )


def compare(groups: dict[str, list[str]]) -> dict:
    return {name: {"runs": runs, "frontier": frontier(runs), "neurons": neurons(runs)} for name, runs in groups.items()}


def print_summary(out: dict) -> None:
    print(
        "\n| group | active | KL | KL spread (gap units) | offset spread (median) | offset move (median) | pairwise Pearson | "
        "signal share (d_lo) | top 5% Pearson (d_lo) | unstable share |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, result in out.items():
        print(summary_row(name, result))


def main():
    out = compare(GROUPS | SWEEP)
    for name, result in out.items():
        print_group(name, result)
    print_summary(out)
    (HERE / "stability.json").write_text(json.dumps(out, indent=1))
    print(f"\n[saved] {HERE / 'stability.json'}")


if __name__ == "__main__":
    main()
