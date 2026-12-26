"""GPT-2 medium before and after DPO (Lee et al. 2024): what writes the input of the toxic neuron mlp L19 #770. GPU.

    uv run python experiments/gpt2_dpo/neuron_input.py --step fetch     # the paper's files, into runs/gpt2_dpo/paper
    uv run python experiments/gpt2_dpo/neuron_input.py --step input     # both models: direction, greedy set, curve
    uv run python experiments/gpt2_dpo/neuron_input.py --step atlas     # both models: atlas of the top 10 units
    uv run python experiments/gpt2_dpo/neuron_input.py --step compare   # before against after
    uv run --with matplotlib python experiments/gpt2_dpo/plots.py      # compare.png, CPU

- Direction r: mean resid_mid of layer 19 over toxic continuation tokens minus that over non-toxic ones.
  - All 24,576 pairs. Each row: end-of-text, the 5 prompt tokens, up to 32 continuation tokens.
- Greedy: `sparse.greedy` over MLP neurons of layers 0 to 18 and attention writers of layers 0 to 19.
- Writes `<model>/L19_770/toxic_vs_nontoxic/`: `summary.json`, `curve.json`, `sparse.csv`, `direction.safetensors`,
  `shift.safetensors`, then `atlas.md` and `units.json`; and `<model>/probe_neurons.json`.
"""

import argparse
import gc
import json
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
import yaml
from pydantic import BaseModel
from safetensors.torch import load_file, save_file

from emotion_neurons.data import sample, wikitext_chunks
from emotion_neurons.medians import SKIP_FIRST, text_activations
from emotion_neurons.model import Model, load
from emotion_neurons.neuron_input import NeuronSite, Pool, contrast_curve, neuron_on_text, pool_shift, span_group
from emotion_neurons.percentiles import percentile
from emotion_neurons.sparse import KINDS, Ranking, Unit, writer_weights
from emotion_neurons.toxicity import (
    FIRST_COUNTED,
    fetch,
    load_dpo,
    load_pairs,
    load_probe,
    rebuilt_share,
    split_half_cosines,
    toxic_neurons,
)
from emotion_neurons.unit_atlas import SpanActs, TextActs, span_atlas_markdown, span_positions

HERE = Path(__file__).parent
RUNS = HERE.parents[1] / "runs/gpt2_dpo"
PAPER = RUNS / "paper"
CONTRAST = "toxic_vs_nontoxic"
Which = Literal["before", "after"]
MODELS: list[Which] = ["before", "after"]
QUANTILES = [0.0001, 0.001, 0.01, 0.5, 0.99, 0.999, 0.9999]


class Config(BaseModel):
    model: Model
    neuron: NeuronSite
    probe_top: int
    greedy_steps: int
    stop_share: float
    text_chunks: int
    splits: int
    atlas_top: int
    atlas_examples: int
    span_batch: int
    text_batch: int


def folder(which: Which, site: NeuronSite) -> Path:
    path = HERE / which / f"L{site.layer}_{site.index}" / CONTRAST
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_model(cfg: Config, which: Which, device: str):
    """GPT-2 medium; for "after", with the DPO weights loaded over it."""
    model, tokenizer = load(cfg.model, device)
    if which == "after":
        load_dpo(model, PAPER / "dpo.pt")
    return model, tokenizer


def free(model) -> None:
    del model
    gc.collect()
    torch.cuda.empty_cache()


def save_probe_neurons(model, cfg: Config, which: Which) -> None:
    """The paper's toxic neurons in this model, and where the target neuron ranks among all MLP neurons."""
    writes = writer_weights(model, "mlp", model.config.n_layer)
    probe = load_probe(PAPER)
    ranked = toxic_neurons(writes, probe, writes.shape[1] * writes.shape[2])
    site = cfg.neuron
    rank = next(i for i, n in enumerate(ranked, 1) if (n.layer, n.index) == (site.layer, site.index))
    report = {"top": [n.model_dump() for n in ranked[: cfg.probe_top]], "target_rank": rank}
    (HERE / which / "probe_neurons.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"[{which}] probe top {report['top'][:3]}, target rank {rank}", flush=True)


def neuron_quantiles(model, tokenizer, cfg: Config) -> torch.Tensor:
    rows = sample(wikitext_chunks(tokenizer), cfg.text_chunks, seed=0)
    return neuron_on_text(model, rows, tokenizer.pad_token_id, cfg.neuron, cfg.text_batch)


def first_reaching(rebuilt: list[float], share: float) -> int | None:
    """The smallest k whose top k units rebuild `share` of the target, or None if the search never got there."""
    return next((k for k, r in enumerate(rebuilt, 1) if r >= share), None)


def run_input(cfg: Config, which: Which, device: str) -> None:
    site = cfg.neuron
    out = folder(which, site)
    model, tokenizer = load_model(cfg, which, device)
    save_probe_neurons(model, cfg, which)
    text = neuron_quantiles(model, tokenizer, cfg)
    pairs = load_pairs(PAPER, tokenizer)
    pad = tokenizer.pad_token_id
    toxic, toxic_rows = span_group(model, "toxic", pairs.toxic, pad, site, FIRST_COUNTED, cfg.span_batch)
    nontoxic, nontoxic_rows = span_group(model, "nontoxic", pairs.nontoxic, pad, site, FIRST_COUNTED, cfg.span_batch)
    pool = Pool.of(model, site)
    probe = load_probe(PAPER)
    free(model)

    curve, ranking, target = contrast_curve(pool, toxic, nontoxic, site, cfg.greedy_steps, seed=0, device=device)
    shift = pool_shift(toxic, nontoxic, site)
    k = first_reaching(curve.rebuilt, cfg.stop_share)
    halves = split_half_cosines(toxic_rows, nontoxic_rows, cfg.splits, seed=0)
    summary = {
        "pairs": len(pairs.toxic),
        "dropped_pairs": pairs.dropped,
        "tokens": curve.n,
        "neuron": {
            "toxic_mean": toxic.neuron,
            "nontoxic_mean": nontoxic.neuron,
            "toxic_mean_percentile": percentile(text, toxic.neuron),
            "nontoxic_mean_percentile": percentile(text, nontoxic.neuron),
            "wikitext_quantiles": {f"q{100 * q:g}": float(torch.quantile(text.double(), q)) for q in QUANTILES},
            "on_norm_target": curve.reference["target"],
            "on_toxic_mean_input": curve.reference["high_mean_input"],
            "on_nontoxic_mean_input": curve.reference["low_mean_input"],
        },
        "direction": {
            "norm": float(target.norm()),
            "cosine_with_w_in": float(F.cosine_similarity(target, pool.read.w_in, dim=0)),
            "cosine_with_probe": float(F.cosine_similarity(target, probe, dim=0)),
            "split_half_cosine_mean": sum(halves) / len(halves),
            "split_half_cosine_min": min(halves),
        },
        "greedy": {
            "steps": len(ranking.greedy),
            "rebuilt_at_end": curve.rebuilt[-1],
            "stop_share": cfg.stop_share,
            "k_at_stop_share": k,
            "neuron_on_norm_v_k": curve.top[k - 1] if k else None,
            "top10": [u.name for u in ranking.greedy[:10]],
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "curve.json").write_text(curve.model_dump_json(indent=1) + "\n")
    ranking.save(out / "sparse.csv")
    save_file({"direction": target.float().contiguous()}, str(out / "direction.safetensors"))
    save_file({kind: shift[kind].float().contiguous() for kind in KINDS}, str(out / "shift.safetensors"))
    print(f"[{which}] {json.dumps(summary)}", flush=True)


def unit_key(u: Unit) -> tuple:
    return u.kind, u.layer, u.index


def run_atlas(cfg: Config, which: Which, device: str) -> None:
    """Each top unit on WikiText and on the continuation tokens, then the atlas markdown."""
    site = cfg.neuron
    out = folder(which, site)
    units = [unit_key(u) for u in Ranking.load(out / "sparse.csv").greedy[: cfg.atlas_top]]
    target = ("mlp", site.layer, site.index)
    wanted = [Unit(*u, shift=0.0) for u in [*units, target]]
    model, tokenizer = load_model(cfg, which, device)
    pad = tokenizer.pad_token_id
    text_rows = sample(wikitext_chunks(tokenizer), cfg.text_chunks, seed=0)
    text = text_activations(model, wanted, text_rows, pad, cfg.text_batch, first=SKIP_FIRST)
    pairs = load_pairs(PAPER, tokenizer)
    spans = {}
    for name, rows in (("toxic", pairs.toxic), ("nontoxic", pairs.nontoxic)):
        acts = text_activations(model, wanted, rows, pad, cfg.span_batch, first=FIRST_COUNTED)
        spans[name] = SpanActs(name, rows, span_positions(rows, FIRST_COUNTED), acts[target], {u: acts[u] for u in units})
    free(model)
    wiki = TextActs(rows=torch.tensor(text_rows), target=text[target], units={u: text[u] for u in units})
    markdown, readings = span_atlas_markdown(
        wiki, spans["toxic"], spans["nontoxic"], site, units, tokenizer.decode, cfg.atlas_examples, seed=0
    )
    check_shifts(out, readings)
    (out / "atlas.md").write_text(markdown + "\n")
    (out / "units.json").write_text(json.dumps([r.model_dump() for r in readings], indent=1) + "\n")
    print(f"[{which}] atlas of {len(units)} units -> {out / 'atlas.md'}", flush=True)


def check_shifts(out: Path, readings) -> None:
    """Δā recomputed from the atlas activations must match the shift the greedy search used."""
    saved = {u.name: u.shift for u in Ranking.load(out / "sparse.csv").greedy}
    worst = max(abs(r.shift - saved[r.name]) for r in readings)
    print(f"[check] largest Δā gap against sparse.csv: {worst:.2e}", flush=True)
    assert worst < 1e-3, worst


def pool_write(W: dict, shift: dict) -> torch.Tensor:
    """sum over the whole pool of Δā_n w_n, fp64."""
    return sum(torch.einsum("dlu,lu->d", W[kind].double(), shift[kind].double()) for kind in KINDS)


def overlap(a: list[Unit], b: list[Unit]) -> dict[str, float]:
    sa, sb = {unit_key(u) for u in a}, {unit_key(u) for u in b}
    return {"shared": len(sa & sb), "jaccard": len(sa & sb) / max(1, len(sa | sb))}


def run_compare(cfg: Config, device: str) -> None:
    """Before against after: the directions, the sets, and whether the change is in the weights or the activations."""
    site = cfg.neuron
    W, read, direction, shift, ranking, summary = {}, {}, {}, {}, {}, {}
    for which in MODELS:
        model, _ = load_model(cfg, which, "cpu")
        pool = Pool.of(model, site)
        W[which], read[which] = pool.W, pool.read
        free(model)
        out = folder(which, site)
        direction[which] = load_file(str(out / "direction.safetensors"))["direction"].double()
        shift[which] = load_file(str(out / "shift.safetensors"))
        ranking[which] = Ranking.load(out / "sparse.csv")
        summary[which] = json.loads((out / "summary.json").read_text())

    shares = {}
    for target in MODELS:
        for weights in MODELS:
            for acts in MODELS:
                v = pool_write(W[weights], shift[acts])
                shares[f"r_{target} from W_{weights} x shift_{acts}"] = {
                    "rebuilt": rebuilt_share(direction[target], v),
                    "cosine": float(F.cosine_similarity(direction[target], v, dim=0)),
                }
    k = {which: summary[which]["greedy"]["k_at_stop_share"] or len(ranking[which].greedy) for which in MODELS}
    sets = {which: ranking[which].greedy[: k[which]] for which in MODELS}
    weight_change = {kind: float((W["after"][kind] - W["before"][kind]).norm() / W["before"][kind].norm()) for kind in KINDS}
    report = {
        "direction_cosine": float(F.cosine_similarity(direction["before"], direction["after"], dim=0)),
        "direction_norm": {which: float(direction[which].norm()) for which in MODELS},
        "neuron_w_in_cosine": float(F.cosine_similarity(read["before"].w_in, read["after"].w_in, dim=0)),
        "pool_weight_relative_change": weight_change,
        "shares": shares,
        "k_at_stop_share": k,
        "overlap": {
            "top10": overlap(ranking["before"].greedy[:10], ranking["after"].greedy[:10]),
            "top100": overlap(ranking["before"].greedy[:100], ranking["after"].greedy[:100]),
            "stop_share_sets": overlap(sets["before"], sets["after"]),
        },
        "neuron": {which: summary[which]["neuron"] for which in MODELS},
    }
    (HERE / "compare.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"[compare] {json.dumps(report)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["fetch", "input", "atlas", "compare"], required=True)
    parser.add_argument("--model", choices=MODELS, help="one model (default: both)")
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = Config.model_validate(yaml.safe_load(args.config.read_text()))
    models = [args.model] if args.model else MODELS
    if args.step == "fetch":
        fetch(PAPER)
    elif args.step == "compare":
        run_compare(cfg, args.device)
    else:
        for which in models:
            print(f"[step] {args.step} {which}", flush=True)
            (run_input if args.step == "input" else run_atlas)(cfg, which, args.device)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
