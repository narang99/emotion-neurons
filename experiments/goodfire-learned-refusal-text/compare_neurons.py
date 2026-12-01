"""Which neurons' bands change when refusal replies are in the training text. CPU, seconds.

    python experiments/goodfire-learned-refusal-text/compare_neurons.py

- Bands at lr 0.001 for 10 epochs, layers 0 to 31: general text (seeds 0, 1) and general text plus refusal replies
  (seeds 0, 1). The lower lr makes single thresholds stable across seeds (`goodfire-learned-thresholds-lr`).
- Offsets `d_lo`, `d_hi` per neuron, in units of the start width (as in `goodfire-learned-thresholds-seeds`).
- Effect per neuron: the mean offset of the refusal fits minus the mean of the general fits.
  - The refusal fits are sparser overall (active 0.092 against 0.098 on general text), so every layer shifts:
    `d_lo` down and `d_hi` up on average. That shift is not about single neurons.
  - So the effect is centred: the median effect of its layer is taken off. A changed neuron moves against its layer.
- Null per neuron: the same contrast with the seeds crossed, `(gen0 - gen1 + ref0 - ref1) / 2`.
  - With no effect, it has the same variance as the effect: each is a difference of two means of two fits.
  - A neuron changes if its effect, on `d_lo` or `d_hi`, is above the 99.9th percentile of the null's size in its layer.
  - So about 0.2% of neurons per layer pass by chance (two offsets). The excess over that is the signal.
- Direction of a change: `d_lo` down or `d_hi` up widens the band (more of the neuron ablated); the opposite narrows it
  (more of the neuron kept active).
- Overlap: the changed neurons of layers 0 to 17 against the greedy order of `refusal-set-ablation`
  (the MLP neurons that rebuild the refusal direction at layer 18), its top 300, 1000 and 10,000.
- Writes neurons.json and neurons.md next to this script, and prints the table.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).parent
FITS = {
    "general_seed0": HERE / "train_general_lr0p001_k0_seed0",
    "general_seed1": HERE / "train_general_lr0p001_k0_seed1",
    "refusal_seed0": HERE / "train_mix30_lr0p001_k0_seed0",
    "refusal_seed1": HERE / "train_mix30_lr0p001_k0_seed1",
}
GREEDY = Path("runs/refusal-set-ablation/greedy_order/orders.safetensors")
GREEDY_TOPS = [300, 1000, 10000]
NULL_QUANTILE = 0.999
WIDTH_FLOOR = 1e-6


def offsets(run: Path) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """(d_lo, d_hi) as [layer, neuron], and the layers."""
    t = load_file(str(run / "thresholds.safetensors"))
    width = (t["start_hi"] - t["start_lo"]).clamp(min=WIDTH_FLOOR)
    return (t["lo"] - t["start_lo"]) / width, (t["hi"] - t["start_hi"]) / width, t["layers"].tolist()


def changed(effect: torch.Tensor, null: torch.Tensor) -> torch.Tensor:
    """Per layer: effect size above the NULL_QUANTILE of the null's size."""
    cut = null.abs().quantile(NULL_QUANTILE, dim=1, keepdim=True)
    return effect.abs() > cut


def greedy_sets(layers: list[int], n_neurons: int) -> dict[int, torch.Tensor]:
    """Per top size: a [layer, neuron] mask of the greedy refusal neurons. Its pool is layers 0 to 17."""
    t = load_file(str(GREEDY))
    order = t["greedy/order"]
    pool_layers = t["pool/layer"].tolist()
    width = int(t["pool/width"][0])
    sets = {}
    for top in GREEDY_TOPS:
        mask = torch.zeros(len(layers), n_neurons, dtype=torch.bool)
        for flat in order[:top].tolist():
            mask[layers.index(pool_layers[flat // width]), flat % width] = True
        sets[top] = mask
    return sets


def main():
    fits = {name: offsets(run) for name, run in FITS.items()}
    layers = fits["general_seed0"][2]
    out = {"layers": layers, "per_layer": [], "greedy_overlap": {}}
    masks = {}
    for side, i in (("lo", 0), ("hi", 1)):
        g0, g1, r0, r1 = (fits[n][i] for n in FITS)
        raw = (r0 + r1) / 2 - (g0 + g1) / 2
        effect = raw - raw.median(dim=1, keepdim=True).values
        null = (g0 - g1 + r0 - r1) / 2
        null = null - null.median(dim=1, keepdim=True).values
        masks[side] = (changed(effect, null), effect, raw)
    any_changed = masks["lo"][0] | masks["hi"][0]
    lo_effect, hi_effect = masks["lo"][1], masks["hi"][1]
    narrowed = (masks["lo"][0] & (lo_effect > 0)) | (masks["hi"][0] & (hi_effect < 0))
    widened = (masks["lo"][0] & (lo_effect < 0)) | (masks["hi"][0] & (hi_effect > 0))
    n_neurons = any_changed.shape[1]
    for row, layer in enumerate(layers):
        out["per_layer"].append(
            {
                "layer": layer,
                "changed": int(any_changed[row].sum()),
                "changed_share": float(any_changed[row].float().mean()),
                "narrowed": int(narrowed[row].sum()),
                "widened": int(widened[row].sum()),
                "median_lo_shift": float(masks["lo"][2][row].median()),
                "median_hi_shift": float(masks["hi"][2][row].median()),
            }
        )
    early = [layers.index(layer) for layer in range(18)]
    for top, greedy in greedy_sets(layers, n_neurons).items():
        g = greedy[early]
        c = any_changed[early]
        n = narrowed[early]
        out["greedy_overlap"][str(top)] = {
            "greedy_changed_share": float(c[g].float().mean()),
            "other_changed_share": float(c[~g].float().mean()),
            "greedy_changed": int((c & g).sum()),
            "greedy_narrowed_share": float(n[g].float().mean()),
            "other_narrowed_share": float(n[~g].float().mean()),
        }
    strongest = (lo_effect.abs() + hi_effect.abs()).flatten().topk(30).indices
    out["strongest"] = [
        {
            "layer": layers[i // n_neurons],
            "neuron": i % n_neurons,
            "d_lo_effect": float(lo_effect.flatten()[i]),
            "d_hi_effect": float(hi_effect.flatten()[i]),
        }
        for i in strongest.tolist()
    ]
    (HERE / "neurons.json").write_text(json.dumps(out, indent=1))

    lines = [
        f"Changed: centred effect above the {NULL_QUANTILE:.1%} quantile of the centred seed-crossed null in its layer (about 0.2% by chance).",
        "",
        "| layer | changed | share | narrowed (more kept) | widened (more ablated) | layer shift of d_lo | layer shift of d_hi |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in out["per_layer"]:
        lines.append(
            f"| {r['layer']} | {r['changed']} | {r['changed_share']:.4f} | {r['narrowed']} | {r['widened']} | "
            f"{r['median_lo_shift']:+.4f} | {r['median_hi_shift']:+.4f} |"
        )
    lines += [
        "",
        "| greedy top | changed in it | changed share in it | elsewhere (layers 0-17) | narrowed share in it | elsewhere |",
        "|---|---|---|---|---|---|",
    ]
    for top, o in out["greedy_overlap"].items():
        lines.append(
            f"| {top} | {o['greedy_changed']} | {o['greedy_changed_share']:.4f} | {o['other_changed_share']:.4f} | "
            f"{o['greedy_narrowed_share']:.4f} | {o['other_narrowed_share']:.4f} |"
        )
    text = "\n".join(lines)
    (HERE / "neurons.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
