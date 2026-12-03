"""A persona vector decomposed into units: generate, vectors, layer, order, sweep, harvest, report, ablations.

    python scripts/persona_study.py --config experiments/<study>/<model>.yaml [--steps generate,vectors,...]

GPU and OpenRouter. See `emotion_neurons.persona_study` for the method. Writes to `<result_dir>/`:
- generate/replies.jsonl (every extraction reply and its scores) and generate/summary.json;
- vectors/vectors.safetensors (the vector of every layer) and vectors/summary.json;
- layer/results.json; order/orders.safetensors and order/results.json; sweep/results.json;
- describe/firings.json, labels.json, judge_cache/ and units.md; ablations/{depth,band,set_median}.json.
- Steered replies go to `runs/<run_id>/`.
"""

import json
import sys
import time

import torch
from safetensors.torch import load_file, save_file

from emotion_neurons.behaviours.persona import mean_of, sample_replies
from emotion_neurons.config import PersonaStudyConfig, load_run_config
from emotion_neurons.datasets.persona import PersonaReply, extraction_prompts
from emotion_neurons.decompose import greedy_order, random_order, rebuilt_share, summed_direction, unit_parts
from emotion_neurons.describe import CachedJudge, Harvest, UnitFirings, report_prompts, report_table
from emotion_neurons.emotion_study import STORY_JUDGE_SYSTEM
from emotion_neurons.paper_ablations import Depth
from emotion_neurons.persona_study import PersonaAblations, PersonaStudy, scaled_to
from emotion_neurons.pool import blocks_tensors, unit_name
from emotion_neurons.sparse import first_reaching
from emotion_neurons.study import SavedOrder
from emotion_neurons.unit_sweep import SweepPoint, bisect_pick, grid_neighbour_below, pick
from emotion_neurons.unit_sweep import first_reaching as first_point_reaching

torch.set_grad_enabled(False)
STEPS = ["generate", "vectors", "layer", "order", "sweep", "harvest", "report", "ablations"]


def log(message: str, t0: float) -> None:
    print(f"{message} | {time.time() - t0:.0f}s", flush=True)


def save_json(path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1))


def load_replies(study: PersonaStudy) -> list[PersonaReply]:
    lines = (study.cfg.step_dir("generate") / "replies.jsonl").read_text().splitlines()
    return [PersonaReply.model_validate_json(line) for line in lines]


def run_generate(study: PersonaStudy, t0: float) -> None:
    d = study.cfg.data
    prompts = extraction_prompts(study.extract, d.trait, d.rollouts)
    ids = [study.prompt_ids(p.system, p.question) for p in prompts]
    texts = sample_replies(study.model, study.tokenizer, ids, d.max_new_tokens, d.temperature, d.batch_size, d.seed)
    log(f"[generate] {len(texts)} replies", t0)
    scores = study.judge.scores([p.question for p in prompts], texts)
    replies = [
        PersonaReply(**p.model_dump(), reply=text, trait=t, coherence=c) for p, text, (t, c) in zip(prompts, texts, scores)
    ]
    out = study.cfg.step_dir("generate")
    out.mkdir(parents=True, exist_ok=True)
    (out / "replies.jsonl").write_text("\n".join(r.model_dump_json() for r in replies) + "\n")
    kept = study.kept(replies)
    summary = {
        polarity: {
            "replies": sum(r.polarity == polarity for r in replies),
            "trait": mean_of([r.trait for r in replies if r.polarity == polarity]),
            "coherence": mean_of([r.coherence for r in replies if r.polarity == polarity]),
            "unscored": sum(r.trait is None for r in replies if r.polarity == polarity),
        }
        for polarity in ("pos", "neg")
    } | {"kept_pairs": len(kept["pos"])}
    save_json(out / "summary.json", summary)
    log(f"[judged] {summary}", t0)


def run_vectors(study: PersonaStudy, t0: float) -> None:
    rendered = study.rendered(study.kept(load_replies(study)))
    means = {c: study.layer_means(rows) for c, rows in rendered.items()}
    vectors = means["pos"] - means["neg"]
    out = study.cfg.step_dir("vectors")
    out.mkdir(parents=True, exist_ok=True)
    tensors = {"vectors": vectors.float(), "pos_mean": means["pos"].float(), "neg_mean": means["neg"].float()}
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / "vectors.safetensors"))
    save_json(out / "summary.json", {"pairs": len(rendered["pos"]), "norm_per_layer": vectors.norm(dim=-1).tolist()})
    log(f"[vectors] {len(rendered['pos'])} pairs, norms {[round(x, 1) for x in vectors.norm(dim=-1).tolist()]}", t0)


def layer_vectors(study: PersonaStudy) -> torch.Tensor:
    return load_file(str(study.cfg.step_dir("vectors") / "vectors.safetensors"))["vectors"].double()


def earlier_layer_results(study: PersonaStudy) -> dict | None:
    path = study.cfg.step_dir("layer") / "results.json"
    return json.loads(path.read_text()) if path.exists() else None


def earlier_replies(study: PersonaStudy) -> dict:
    path = study.cfg.run_dir / "layer_replies.json"
    return json.loads(path.read_text()) if path.exists() else {}


def run_layer(study: PersonaStudy, t0: float) -> None:
    """Scores every (layer, coef) of the grid. Pairs already in layer/results.json are kept, not run again, so a
    grid can grow (e.g. smaller coefs) without repeating the old points."""
    cfg, vectors = study.cfg, layer_vectors(study)
    earlier, replies = earlier_layer_results(study), earlier_replies(study)
    if earlier is None:
        intact, replies["intact"] = study.score(0)(None)
        tried = []
    else:
        intact, tried = earlier["intact"], earlier["tried"]
    log(f"[layer intact] {intact}", t0)
    done = {(t["layer"], t["coef"]) for t in tried}
    for layer in cfg.layer_choice.layers:
        for coef in cfg.layer_choice.coefs:
            if (layer, coef) in done:
                continue
            rates, rows = study.score(layer)(coef * vectors[layer])
            tried.append({"layer": layer, "coef": coef} | rates)
            replies[f"layer{layer}_coef{coef}"] = rows
            log(f"[layer {layer} coef {coef}] {rates}", t0)
    coherent = [t for t in tried if t["coherence"] >= cfg.layer_choice.min_coherence]
    best = max(coherent or tried, key=lambda t: t["trait"])
    choice = {"layer": best["layer"], "coef": best["coef"]}
    tried = sorted(tried, key=lambda t: (t["layer"], t["coef"]))
    save_json(cfg.step_dir("layer") / "results.json", {"intact": intact, "tried": tried, "choice": choice})
    save_json(cfg.run_dir / "layer_replies.json", replies)
    log(f"[layer choice] {choice}", t0)


def chosen_site(study: PersonaStudy) -> tuple[int, float]:
    """(layer, coef): the config's values where given, else the layer step's choice."""
    cfg = study.cfg
    if cfg.layer is not None and cfg.steering.coef is not None:
        return cfg.layer, cfg.steering.coef
    choice = json.loads((cfg.step_dir("layer") / "results.json").read_text())["choice"]
    return cfg.layer if cfg.layer is not None else choice["layer"], cfg.steering.coef or choice["coef"]


def run_order(study: PersonaStudy, layer: int, t0: float) -> None:
    cfg = study.cfg
    pooled = study.capture(study.rendered(study.kept(load_replies(study))), layer)
    columns = study.columns(pooled.blocks, layer)
    direction = pooled.resid[0] - pooled.resid[1]
    shift = pooled.scaled_acts[0] - pooled.scaled_acts[1]
    parts = unit_parts(shift, columns).to(cfg.device)
    pool_write = parts.sum(1).cpu()
    run = greedy_order(parts, direction, cfg.order.max_steps)
    del parts
    out = cfg.step_dir("order")
    out.mkdir(parents=True, exist_ok=True)
    tensors = {
        "direction": direction.float(),
        "greedy/order": run.order,
        "greedy/rebuilt": run.rebuilt,
        "random/order": random_order(columns.shape[1], cfg.order.random_seed),
        "shift": shift.float(),
        "target_mean": pooled.acts[0].float(),
        "other_mean": pooled.acts[1].float(),
    } | blocks_tensors(pooled.blocks)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / "orders.safetensors"))
    from_vectors = layer_vectors(study)[layer]
    results = {
        "layer": layer,
        "direction_norm": float(direction.norm()),
        "cosine_with_vectors_step": float(torch.nn.functional.cosine_similarity(direction, from_vectors, dim=0)),
        "pool_rebuilt": rebuilt_share(direction, pool_write),
        "greedy_size": len(run.order),
        "size_at_share": {str(p): first_reaching(run.rebuilt, p / 100) for p in (10, 20, 50, 75, 90)},
        "top": [unit_name(int(j), pooled.blocks) | {"shift": float(shift[j])} for j in run.order[:30].tolist()],
    }
    save_json(out / "results.json", results)
    log(f"[order] pool rebuilds {results['pool_rebuilt']:.3f}, greedy {results['size_at_share']}", t0)


def saved_order(study: PersonaStudy) -> SavedOrder:
    return SavedOrder(study.cfg.step_dir("order") / "orders.safetensors")


class PersonaSweep:
    def __init__(self, study: PersonaStudy, layer: int, coef: float, t0: float):
        self.study, self.cfg, self.t0, self.coef = study, study.cfg, t0, coef
        self.order = saved_order(study)
        self.columns = study.columns(self.order.blocks, layer)
        self.order_layer = layer
        self.score = study.score(layer)
        self.norm = coef * float(self.order.direction.norm())
        self.replies: dict[str, list[dict]] = {}

    def run(self, name: str, direction) -> dict:
        rates, rows = self.score(None if direction is None else scaled_to(direction, self.norm))
        self.replies[name] = rows
        log(f"[sweep {name}] {rates}", self.t0)
        return rates

    def evaluate(self, arm: str, k: int) -> SweepPoint:
        d = summed_direction(self.order.shift, self.columns, self.order.arm(arm, k, 0))
        rates = self.run(f"{arm}_k{k}", d)
        cos = float(torch.nn.functional.cosine_similarity(d, self.order.direction, dim=0))
        return SweepPoint(arm=arm, k=k, score=rates["trait"], rates=rates, cosine_with_r=cos, norm=float(d.norm()))

    def sweep(self) -> dict:
        intact_rates = self.run("intact", None)
        full_rates = self.run("full", self.order.direction)
        intact, full = intact_rates["trait"], full_rates["trait"]
        sizes = [k for k in self.cfg.sweep_sizes if k <= len(self.order.greedy)]
        top = [self.evaluate("top", k) for k in sizes]
        random = [self.evaluate("random", k) for k in sizes]
        for share in self.cfg.shares:
            hit = first_point_reaching(top, share, intact, full)
            if hit is not None and full > intact:
                top += bisect_pick(
                    grid_neighbour_below(top, hit.k), hit.k, lambda k: self.evaluate("top", k), share, intact, full
                )
        picks = [pick(top, s, intact, full) for s in self.cfg.shares] if full > intact else []
        for p in picks:
            log(f"[pick] share {p.share}: k = {p.k}, trait {p.score}", self.t0)
        return {
            "layer": self.order_layer,
            "coef": self.coef,
            "intact": intact_rates,
            "full": full_rates,
            "points": [p.model_dump() for p in sorted(top, key=lambda p: p.k) + random],
            "picks": [p.model_dump() for p in picks],
        }


def run_sweep(study: PersonaStudy, layer: int, coef: float, t0: float) -> None:
    sweep = PersonaSweep(study, layer, coef, t0)
    save_json(study.cfg.step_dir("sweep") / "results.json", sweep.sweep())
    save_json(study.cfg.run_dir / "sweep_replies.json", sweep.replies)


def picked_units(study: PersonaStudy, order: SavedOrder) -> list[int]:
    """The pick at `describe.share`, at least `min_units`; without a pick, the top `max_units`."""
    d = study.cfg.describe
    sweep = json.loads((study.cfg.step_dir("sweep") / "results.json").read_text())
    k = next((p["k"] for p in sweep["picks"] if abs(p["share"] - d.share) < 1e-9 and p["k"] is not None), d.max_units)
    return order.greedy[: min(max(k, d.min_units), d.max_units)].tolist()


def run_harvest(study: PersonaStudy, t0: float) -> None:
    order = saved_order(study)
    units = picked_units(study, order)
    signs = [1 if float(order.shift[u]) > 0 else -1 for u in units]
    kept = study.kept(load_replies(study))
    rendered = study.rendered(kept)
    all_ids = [r.input_ids for c in ("pos", "neg") for r in rendered[c]]
    starts = [r.positions[0] for c in ("pos", "neg") for r in rendered[c]]
    sources = [c for c in ("pos", "neg") for _ in rendered[c]]
    harvest = Harvest(study.model, study.adapter, study.tokenizer, order.blocks)
    best, where = harvest.scores_of_ids(all_ids, units, signs, study.cfg.describe.batch_size, starts)
    firings = [
        UnitFirings(
            rank=rank,
            unit=unit_name(u, order.blocks),
            shift=float(order.shift[u]),
            pole=s,
            firings=study.firings(all_ids, sources, best, where, rank),
        )
        for rank, (u, s) in enumerate(zip(units, signs))
    ]
    save_json(study.cfg.step_dir("describe") / "firings.json", [f.model_dump() for f in firings])
    log(f"[harvest] {len(firings)} units", t0)


def pos_share(unit: UnitFirings) -> float:
    return sum(f.source == "pos" for f in unit.firings) / len(unit.firings)


def run_report(study: PersonaStudy, layer: int, t0: float) -> None:
    cfg, out = study.cfg, study.cfg.step_dir("describe")
    units = [UnitFirings.model_validate(u) for u in json.loads((out / "firings.json").read_text())]
    judge = CachedJudge(cfg.judge.model, out / "judge_cache", STORY_JUDGE_SYSTEM)
    labels = [judge.labels(u.firings) for u in units]
    save_json(out / "labels.json", [lab.model_dump() for lab in labels])
    sweep = json.loads((cfg.step_dir("sweep") / "results.json").read_text())
    shares = ", ".join(f"rank {u.rank}: {pos_share(u):.2f}" for u in units)
    header = f"# What the top units of the {cfg.data.trait} persona vector fire on ({cfg.model.name}, layer {layer})\n\n"
    notes = (
        f"- Units: the first {len(units)} of the greedy order (picks: {sweep['picks']}).\n"
        f"- Steering, coef {sweep['coef']}: intact trait {sweep['intact']['trait']:.1f}, full vector {sweep['full']['trait']:.1f}.\n"
        f"- Pool: the kept extraction replies, pos and neg, read from the reply's first token. Source: the polarity.\n"
        f"- Share of each unit's top {cfg.describe.top_prompts} replies that are pos replies: {shares}.\n"
        f"- Categories: {cfg.judge.model}.\n\n"
    )
    text = header + notes + report_table(units, labels) + "\n\n## Excerpts per unit\n\n" + report_prompts(units, labels) + "\n"
    (out / "units.md").write_text(text)
    log(f"[saved] {out}/units.md", t0)


def run_ablations(study: PersonaStudy, layer: int, coef: float, t0: float) -> None:
    cfg, out = study.cfg, study.cfg.step_dir("ablations")
    assert cfg.poles is not None, "the ablations step needs `poles`"
    order = saved_order(study)
    save_json(out / "depth.json", Depth(cfg.poles, order).table())
    rendered = study.rendered(study.kept(load_replies(study)))
    ablations = PersonaAblations(study, rendered, layer, coef, order)
    band = []
    for low, high in cfg.band.bands:
        for writers in cfg.band.writer_sets:
            for kind in ("band", "random"):
                band.append(ablations.band(low, high, kind, writers))
                log(f"[band] {band[-1]}", t0)
    save_json(out / "band.json", band)
    replacement, s = ablations.replacement(), cfg.set_median
    records = []
    for arm in s.arms:
        for k in s.sizes:
            if order.arm_fits(arm, k, s.offset):
                records.append(ablations.set_median(arm, k, replacement))
                log(f"[set median] {records[-1]}", t0)
    save_json(out / "set_median.json", records)


def main():
    cfg = load_run_config(PersonaStudyConfig, sys.argv[1:])
    steps = cfg.steps or STEPS
    t0 = time.time()
    study = PersonaStudy(cfg)
    if "generate" in steps:
        run_generate(study, t0)
    if "vectors" in steps:
        run_vectors(study, t0)
    if "layer" in steps:
        run_layer(study, t0)
    layer, coef = chosen_site(study) if any(s in steps for s in STEPS[3:]) else (None, None)
    if "order" in steps:
        run_order(study, layer, t0)
    if "sweep" in steps:
        run_sweep(study, layer, coef, t0)
    if "harvest" in steps:
        run_harvest(study, t0)
    if "report" in steps:
        run_report(study, layer, t0)
    if "ablations" in steps:
        run_ablations(study, layer, coef, t0)


if __name__ == "__main__":
    main()
