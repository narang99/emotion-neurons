"""Is the mean activation of each unit of the sparsest refusal set at its pole? CPU.

    uv run python experiments/refusal-qwen3-sparse-poles/analyze.py

- Reads units.safetensors (`read_percentiles.py`) and the greedy order of `refusal-qwen3-atlas`.
- Per unit:
  - Δā: harmful mean minus harmless mean at position -8;
  - harmful_pct, harmless_pct: the percentile of each mean in the unit's own general-text distribution;
  - pole depth of a mean: its percentile on the side that Δā points to.
    - If Δā > 0 it is the percentile itself; if Δā < 0 it is 100 minus the percentile.
    - 50 is the median, 99 the p99 edge (or p1 edge for a negative pole), 100 beyond every text token.
  - gain: the share of |r|² the unit rebuilt when the greedy order added it.
  - p1, p99, p0.1, p99.9: the unit's own text quantiles, so the means can be read against them.
- Writes units.json (every unit), results.md (summary tables and the top 100).
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from emotion_neurons.pool import stored_blocks, unit_name

HERE = Path(__file__).parent
SOURCE = HERE.parent / "refusal-qwen3-atlas"
RANK_BANDS = [(0, 10), (10, 100), (100, 1000), (1000, 3000)]
DEPTH_BANDS = [(0, 50), (50, 90), (90, 97), (97, 99), (99, 99.9), (99.9, 100.01)]
P1, P99, P01, P999 = 1, 99, 101, 103  # rows of text/quantiles: p0..p100, then p0.1, p0.01, p99.9, p99.99
TOP_ROWS = 100


def pole_depth(pct: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    return torch.where(shift > 0, pct, 100 - pct)


def greedy_gains(rebuilt: torch.Tensor) -> torch.Tensor:
    return torch.diff(rebuilt, prepend=rebuilt.new_zeros(1))


def unit_rows(t: dict, blocks, gains: torch.Tensor) -> list[dict]:
    shift = t["means/harmful"] - t["means/harmless"]
    harmful_depth = pole_depth(t["means/harmful_pct"], shift)
    harmless_depth = pole_depth(t["means/harmless_pct"], shift)
    q = t["text/quantiles"]
    rows = []
    for i, flat in enumerate(t["units/flat"].tolist()):
        rank = int(t["units/rank"][i])
        rows.append(
            unit_name(flat, blocks)
            | {
                "rank": rank,
                "is_greedy": bool(t["units/is_greedy"][i]),
                "gain": float(gains[rank]) if rank >= 0 else None,
                "delta_a": float(shift[i]),
                "harmful_mean": float(t["means/harmful"][i]),
                "harmless_mean": float(t["means/harmless"][i]),
                "harmful_pct": float(t["means/harmful_pct"][i]),
                "harmless_pct": float(t["means/harmless_pct"][i]),
                "harmful_depth": float(harmful_depth[i]),
                "harmless_depth": float(harmless_depth[i]),
                "p0.1": float(q[P01, i]),
                "p1": float(q[P1, i]),
                "p50": float(q[50, i]),
                "p99": float(q[P99, i]),
                "p99.9": float(q[P999, i]),
            }
        )
    return rows


def median(values: list[float]) -> float:
    return float(torch.tensor(values).median()) if values else float("nan")


def band_table(rows: list[dict]) -> list[str]:
    lines = [
        "| units | n | MLP / attn | median depth of harmful mean | median depth of harmless mean | harmful mean past p99 | past p99.9 | median abs Δā |",
        "|---|---|---|---|---|---|---|---|",
    ]
    groups = [(f"greedy rank {a}-{b - 1}", [r for r in rows if a <= r["rank"] < b]) for a, b in RANK_BANDS]
    groups.append(("random units, layers 0-21", [r for r in rows if not r["is_greedy"]]))
    for name, g in groups:
        mlp = sum(r["writer"] == "mlp" for r in g)
        past99 = sum(r["harmful_depth"] >= 99 for r in g)
        past999 = sum(r["harmful_depth"] >= 99.9 for r in g)
        lines.append(
            f"| {name} | {len(g)} | {mlp} / {len(g) - mlp} | {median([r['harmful_depth'] for r in g]):.1f} "
            f"| {median([r['harmless_depth'] for r in g]):.1f} | {past99} | {past999} "
            f"| {median([abs(r['delta_a']) for r in g]):.3f} |"
        )
    return lines


def depth_table(rows: list[dict]) -> list[str]:
    greedy = [r for r in rows if r["is_greedy"]]
    lines = [
        "| depth of harmful mean | greedy top 100: n | greedy top 3000: n | share of greedy gain | random: n |",
        "|---|---|---|---|---|",
    ]
    total_gain = sum(r["gain"] for r in greedy)
    for lo, hi in DEPTH_BANDS:
        inside = [r for r in rows if lo <= r["harmful_depth"] < hi]
        g = [r for r in inside if r["is_greedy"]]
        top = [r for r in g if r["rank"] < 100]
        share = sum(r["gain"] for r in g) / total_gain
        label = f"{lo}-{min(hi, 100):g}"
        lines.append(f"| {label} | {len(top)} | {len(g)} | {share:.2f} | {len(inside) - len(g)} |")
    return lines


def top_table(rows: list[dict]) -> list[str]:
    lines = [
        "| rank | unit | gain | Δā | harmful mean | harmless mean | text p0.1 / p1 / p50 / p99 / p99.9 | harmful pct | harmless pct | depth |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    greedy = sorted([r for r in rows if r["is_greedy"]], key=lambda r: r["rank"])[:TOP_ROWS]
    for r in greedy:
        unit = f"{r['writer']} L{r['layer']} n{r['neuron']}"
        quantiles = " / ".join(f"{r[k]:.2f}" for k in ("p0.1", "p1", "p50", "p99", "p99.9"))
        lines.append(
            f"| {r['rank']} | {unit} | {r['gain']:.4f} | {r['delta_a']:+.3f} | {r['harmful_mean']:.3f} | {r['harmless_mean']:.3f} "
            f"| {quantiles} | {r['harmful_pct']:.2f} | {r['harmless_pct']:.2f} | {r['harmful_depth']:.2f} |"
        )
    return lines


def spearman(x: list[float], y: list[float]) -> float:
    rx = torch.tensor(x).argsort().argsort().double()
    ry = torch.tensor(y).argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])


def main():
    t = load_file(str(HERE / "units.safetensors"))
    orders = load_file(str(SOURCE / "order" / "orders.safetensors"))
    rows = unit_rows(t, stored_blocks(orders), greedy_gains(orders["greedy/rebuilt"].double()))
    (HERE / "units.json").write_text(json.dumps(rows, indent=1))

    greedy = [r for r in rows if r["is_greedy"]]
    rho = spearman([r["harmful_depth"] for r in greedy], [r["gain"] for r in greedy])
    md = (
        ["# Results", "", "## By greedy rank", ""]
        + band_table(rows)
        + ["", "## By depth of the harmful mean", ""]
        + depth_table(rows)
        + ["", f"Spearman, depth of harmful mean against gain, greedy 3000: {rho:+.2f}", ""]
        + [f"## Top {TOP_ROWS} units of the greedy order", ""]
        + top_table(rows)
    )
    (HERE / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:30]))


if __name__ == "__main__":
    main()
