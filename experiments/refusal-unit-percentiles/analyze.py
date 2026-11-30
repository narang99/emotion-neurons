"""Delta-a, percentiles of harmful and harmless activations, and importance, per neuron. CPU, about a minute.

    python experiments/refusal-unit-percentiles/analyze.py

Input: neurons.safetensors (read_percentiles.py), the greedy orders of `refusal-multi-position`, W_down.

- Position of a neuron: the post-instruction position whose greedy order gave it its largest gain (as in the merge);
  -1 for a random neuron that is in no order.
- Δā: mean activation at that position, 128 harmful minus 128 harmless train prompts.
- Percentile of a prompt: where its activation falls in the neuron's own distribution over 1M tokens of general text.
  - harmful_pct, harmless_pct: the median over the prompts of each category.
  - Pole depth: how far into the tail the harmful prompts push the neuron, on the side Δā points to:
    harmful_pct if Δā > 0, else 100 - harmful_pct. 50 is the median; 99 is the p99 edge.
- Importance: the neuron's share of r at its position, (Δā w) · r / |r|^2, w its column of W_down.
- Writes neurons.json (one row per neuron) and results.md, and prints the summary.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "refusal-unit-direction"))
from contrib_direction import SOURCE, source_position  # noqa: E402

from emotion_neurons.config import Qwen1Model
from emotion_neurons.models import load_w_down
from emotion_neurons.pool import Block, offsets, stored_blocks

MODEL = Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83")
POST = 5
GROUPS = [("merged MLP rank 0-9", 0, 10), ("rank 10-99", 10, 100), ("rank 100-999", 100, 1000)]
DEPTH_BINS = [(0, 50), (50, 90), (90, 97), (97, 99), (99, 99.9), (99.9, 100.01)]


def flat_index(blocks: list[Block], layer: int, neuron: int) -> int:
    starts = dict(zip(blocks, offsets(blocks)))
    return starts[Block("mlp", layer, 11008)] + neuron


def rows() -> list[dict]:
    t = load_file(str(HERE / "neurons.safetensors"))
    blocks = stored_blocks(load_file(str(SOURCE / "merged_post5" / "orders.safetensors")))
    source = source_position(sum(b.width for b in blocks))
    r = {p: load_file(str(SOURCE / f"order_pos{p}" / "orders.safetensors"))["direction"].double() for p in range(1, POST + 1)}
    harmful = t["prompts/is_harmful"].bool()
    w_cache: dict[int, torch.Tensor] = {}
    out = []
    for i, (layer, neuron) in enumerate(zip(t["neurons/layer"].tolist(), t["neurons/neuron"].tolist())):
        p = int(source[flat_index(blocks, layer, neuron)]) or 1
        col = POST - p  # stored positions run -5..-1
        acts, pct = t["prompts/acts"][:, col, i].double(), t["prompts/percentile"][:, col, i]
        delta = float(acts[harmful].mean() - acts[~harmful].mean())
        if layer not in w_cache:
            w_cache[layer] = load_w_down(MODEL, layer).double()
        w = w_cache[layer][:, neuron]
        harmful_pct, harmless_pct = float(pct[harmful].median()), float(pct[~harmful].median())
        out.append(
            {
                "layer": layer,
                "neuron": neuron,
                "is_merged": bool(t["neurons/is_merged"][i]),
                "mlp_rank": int(t["neurons/mlp_rank"][i]),
                "position": -p,
                "delta_a": delta,
                "harmful_mean": float(acts[harmful].mean()),
                "harmless_mean": float(acts[~harmful].mean()),
                "harmful_pct": harmful_pct,
                "harmless_pct": harmless_pct,
                "pole_depth": harmful_pct if delta > 0 else 100 - harmful_pct,
                "harmless_depth": harmless_pct if delta > 0 else 100 - harmless_pct,
                "share_of_r": float((delta * w) @ r[p] / r[p].norm() ** 2),
            }
        )
    return out


def median(xs: list[float]) -> float:
    return float(torch.tensor(xs).median()) if xs else float("nan")


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = torch.tensor(a).argsort().argsort().double(), torch.tensor(b).argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


def summary(neurons: list[dict]) -> list[str]:
    groups = [(name, [n for n in neurons if n["is_merged"] and lo <= n["mlp_rank"] < hi]) for name, lo, hi in GROUPS]
    groups.append(("random MLP neurons, layers 0-17", [n for n in neurons if not n["is_merged"]]))
    lines = [
        "| neurons | n | median pole depth, harmful | median depth, harmless | median abs Δā | median share of r | Δā > 0 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, g in groups:
        lines.append(
            f"| {name} | {len(g)} | {median([n['pole_depth'] for n in g]):.1f} | {median([n['harmless_depth'] for n in g]):.1f} | "
            f"{median([abs(n['delta_a']) for n in g]):.3f} | {median([n['share_of_r'] for n in g]):.4f} | {sum(n['delta_a'] > 0 for n in g)} |"
        )
    lines += [
        "",
        "Pole depth of the harmful prompts, binned: neurons per bin, and their median share of r.",
        "",
        "| pole depth (percentile of own distribution) | merged top 1000: n | median share of r | random: n | median share of r |",
        "|---|---|---|---|---|",
    ]
    merged = [n for n in neurons if n["is_merged"]]
    random = [n for n in neurons if not n["is_merged"]]
    for lo, hi in DEPTH_BINS:
        m = [n for n in merged if lo <= n["pole_depth"] < hi]
        r = [n for n in random if lo <= n["pole_depth"] < hi]
        lines.append(
            f"| {lo}-{min(hi, 100)} | {len(m)} | {median([n['share_of_r'] for n in m]):.4f} | {len(r)} | {median([n['share_of_r'] for n in r]):.4f} |"
        )
    lines += [
        "",
        "Spearman correlation of pole depth with importance:",
        f"- merged top 1000, depth against share of r: {spearman([n['pole_depth'] for n in merged], [n['share_of_r'] for n in merged]):+.2f}",
        f"- merged top 1000, depth against rank (lower rank = more important): {spearman([n['pole_depth'] for n in merged], [n['mlp_rank'] for n in merged]):+.2f}",
        f"- random, depth against share of r: {spearman([n['pole_depth'] for n in random], [n['share_of_r'] for n in random]):+.2f}",
    ]
    return lines


def main():
    neurons = rows()
    (HERE / "neurons.json").write_text(json.dumps(neurons))
    text = "\n".join(["### Where refusal neurons sit in their own distribution", "", *summary(neurons), ""])
    (HERE / "results.md").write_text(text)
    print(text)
    top = [n for n in neurons if n["is_merged"] and n["mlp_rank"] < 10]
    for n in top:
        print(
            f"rank {n['mlp_rank']} L{n['layer']} n{n['neuron']} pos {n['position']}: Δā {n['delta_a']:+.3f}, harmful pct {n['harmful_pct']:.2f}, harmless pct {n['harmless_pct']:.1f}, share {n['share_of_r']:.4f}"
        )


if __name__ == "__main__":
    main()
