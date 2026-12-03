"""Sparse sets of units for emotion vectors: order, steering sweep, harvest on stories, judged report. GPU, OpenRouter.

    python scripts/emotion_study.py --config experiments/<study>/study.yaml [--steps order,sweep,harvest,report]

See `emotion_neurons.emotion_study`. Writes, per emotion, `<result_dir>/<emotion>/`:
- order/orders.safetensors (as `emotion_neurons.study`, plus `token_norm`) and order/results.json;
- sweep/results.json: the strength calibration, every sweep point and the picks; replies go to `runs/<run_id>/`;
- describe/firings.json, labels.json, judge_cache/ and units.md.
"""

import json
import sys
import time

import torch
from safetensors.torch import save_file

from emotion_neurons.behaviours.emotion import SteeringScore
from emotion_neurons.config import EmotionStudyConfig, load_run_config
from emotion_neurons.decompose import greedy_order, random_order, rebuilt_share, summed_direction, unit_parts
from emotion_neurons.describe import CachedJudge, Harvest, UnitFirings, report_prompts, report_table
from emotion_neurons.emotion_study import STORY_JUDGE_SYSTEM, EmotionStudy, emotion_contrast
from emotion_neurons.pool import blocks_tensors, unit_name
from emotion_neurons.sparse import first_reaching
from emotion_neurons.study import SavedOrder
from emotion_neurons.unit_sweep import SweepPoint, bisect_pick, grid_neighbour_below, pick
from emotion_neurons.unit_sweep import first_reaching as first_point_reaching

torch.set_grad_enabled(False)
STEPS = ["order", "sweep", "harvest", "report"]


def run_order(study: EmotionStudy) -> None:
    cfg, t0 = study.cfg, time.time()
    pooled = study.capture()
    categories = list(study.train)
    columns = study.columns(pooled.blocks)
    print(f"[capture] {sum(len(v) for v in study.train.values())} stories | {time.time() - t0:.0f}s", flush=True)
    for emotion in cfg.emotions:
        direction = emotion_contrast(pooled.resid, categories, emotion)
        shift = emotion_contrast(pooled.scaled_acts, categories, emotion)
        parts = unit_parts(shift, columns).to(cfg.device)
        pool_write = parts.sum(1).cpu()
        run = greedy_order(parts, direction, cfg.order.max_steps)
        del parts
        out = cfg.result_dir / emotion / "order"
        out.mkdir(parents=True, exist_ok=True)
        tensors = {
            "direction": direction.float(),
            "greedy/order": run.order,
            "greedy/rebuilt": run.rebuilt,
            "random/order": random_order(columns.shape[1], cfg.order.random_seed),
            "shift": shift.float(),
            "target_mean": pooled.acts[categories.index(emotion)].float(),
            "token_norm": torch.tensor(pooled.token_norm),
        } | blocks_tensors(pooled.blocks)
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / "orders.safetensors"))
        results = {
            "emotion": emotion,
            "direction_norm": float(direction.norm()),
            "token_norm": pooled.token_norm,
            "pool_rebuilt": rebuilt_share(direction, pool_write),
            "greedy_size": len(run.order),
            "size_at_share": {str(p): first_reaching(run.rebuilt, p / 100) for p in (10, 20, 50, 75, 90)},
            "top": [unit_name(int(j), pooled.blocks) | {"shift": float(shift[j])} for j in run.order[:30].tolist()],
        }
        (out / "results.json").write_text(json.dumps(results, indent=1))
        print(f"[order {emotion}] pool rebuilds {results['pool_rebuilt']:.3f}, greedy {results['size_at_share']}", flush=True)
        study.free_gpu()


class EmotionSweep:
    def __init__(self, study: EmotionStudy, emotion: str):
        self.study, self.cfg, self.emotion = study, study.cfg, emotion
        self.order = SavedOrder(self.cfg.result_dir / emotion / "order" / "orders.safetensors")
        self.columns = study.columns(self.order.blocks)
        token_norm = float(self.order.tensors["token_norm"])
        self.score = SteeringScore(study.model, study.tokenizer, study.adapter, self.cfg.steering, self.cfg.layer, token_norm)
        self.strength = 0.0
        self.replies: dict[str, list[dict]] = {}

    def run(self, name: str, direction, strength: float) -> dict:
        rates, rows = self.score(self.emotion, direction, strength)
        self.replies[name] = rows
        print(f"[{self.emotion} {name}] score {rates['score']:.3f}, broken {rates['broken']:.3f}", flush=True)
        return rates

    def calibrate(self) -> list[dict]:
        """Scores of the full vector per strength; sets `strength` (see the module docstring of `emotion_study`)."""
        s = self.cfg.steering
        tried = []
        for strength in s.strengths:
            rates = self.run(f"full_s{strength}", self.order.direction, strength)
            tried.append({"strength": strength} | rates)
            if rates["score"] >= s.min_score and rates["broken"] <= s.max_broken:
                self.strength = strength
                return tried
        self.strength = max(tried, key=lambda t: t["score"] - t["broken"])["strength"]
        return tried

    def evaluate(self, arm: str, k: int) -> SweepPoint:
        units = self.order.arm(arm, k, 0)
        d = summed_direction(self.order.shift, self.columns, units)
        rates = self.run(f"{arm}_k{k}", d, self.strength)
        cos = float(torch.nn.functional.cosine_similarity(d, self.order.direction, dim=0))
        return SweepPoint(arm=arm, k=k, score=rates["score"], rates=rates["labels"], cosine_with_r=cos, norm=float(d.norm()))

    def sweep(self) -> dict:
        calibration = self.calibrate()
        intact = self.run("intact", None, 0.0)["score"]
        full = next(t for t in calibration if t["strength"] == self.strength)["score"]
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
            print(f"[{self.emotion} pick] share {p.share}: k = {p.k}, score {p.score}", flush=True)
        return {
            "emotion": self.emotion,
            "strength": self.strength,
            "calibration": calibration,
            "intact": intact,
            "full": full,
            "points": [p.model_dump() for p in sorted(top, key=lambda p: p.k) + random],
            "picks": [p.model_dump() for p in picks],
        }


def run_sweep(study: EmotionStudy, emotion: str) -> dict:
    sweep = EmotionSweep(study, emotion)
    result = sweep.sweep()
    study.cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (study.cfg.run_dir / f"{emotion}_sweep_replies.json").write_text(json.dumps(sweep.replies, indent=1))
    return result


def picked_units(study: EmotionStudy, emotion: str, sweep: dict, order: SavedOrder) -> list[int]:
    """The pick at `describe.share`, at least `min_units`; without a pick (no k reaches it), the top `max_units`."""
    d = study.cfg.describe
    k = next((p["k"] for p in sweep["picks"] if abs(p["share"] - d.share) < 1e-9 and p["k"] is not None), d.max_units)
    return order.greedy[: min(max(k, d.min_units), d.max_units)].tolist()


def run_harvest(study: EmotionStudy, emotion: str, sweep: dict) -> list[UnitFirings]:
    order = SavedOrder(study.cfg.result_dir / emotion / "order" / "orders.safetensors")
    units = picked_units(study, emotion, sweep, order)
    signs = [1 if float(order.shift[u]) > 0 else -1 for u in units]
    all_ids, labels = study.all_stories()
    harvest = Harvest(study.model, study.adapter, study.tokenizer, order.blocks)
    best, where = harvest.scores_of_ids(all_ids, units, signs, study.cfg.describe.batch_size, study.cfg.data.split_token)
    top = study.cfg.describe.top_prompts
    return [
        UnitFirings(
            rank=rank,
            unit=unit_name(u, order.blocks),
            shift=float(order.shift[u]),
            pole=s,
            firings=study.firings(all_ids, labels, best, where, rank, top),
        )
        for rank, (u, s) in enumerate(zip(units, signs))
    ]


def own_story_share(unit: UnitFirings, emotion: str) -> float:
    return sum(f.source == emotion for f in unit.firings) / len(unit.firings)


def run_report(study: EmotionStudy, emotion: str, units: list[UnitFirings], sweep: dict) -> str:
    out = study.cfg.result_dir / emotion / "describe"
    judge = CachedJudge(study.cfg.steering.judge, out / "judge_cache", STORY_JUDGE_SYSTEM)
    labels = [judge.labels(u.firings) for u in units]
    (out / "labels.json").write_text(json.dumps([lab.model_dump() for lab in labels], indent=1))
    shares = ", ".join(f"rank {u.rank}: {own_story_share(u, emotion):.2f}" for u in units)
    header = f"# What the top units of the {emotion} vector fire on ({study.cfg.model.name})\n\n"
    notes = (
        f"- Units: the first {len(units)} of the greedy order (picks: {sweep['picks']}).\n"
        f"- Steering: strength {sweep['strength']}, intact score {sweep['intact']:.2f}, full vector {sweep['full']:.2f}.\n"
        f"- Pool: every story, all 13 labels; source = the story's label.\n"
        f"- Share of each unit's top {study.cfg.describe.top_prompts} stories that are {emotion} stories: {shares}.\n"
        f"- Categories: {study.cfg.steering.judge}.\n\n"
    )
    return header + notes + report_table(units, labels) + "\n\n## Excerpts per unit\n\n" + report_prompts(units, labels) + "\n"


def main():
    cfg = load_run_config(EmotionStudyConfig, sys.argv[1:])
    steps = cfg.steps or STEPS
    t0 = time.time()
    study = EmotionStudy(cfg)
    if "order" in steps:
        run_order(study)
    for emotion in cfg.emotions:
        sweep_dir, describe_dir = cfg.result_dir / emotion / "sweep", cfg.result_dir / emotion / "describe"
        sweep_dir.mkdir(parents=True, exist_ok=True)
        describe_dir.mkdir(parents=True, exist_ok=True)
        if "sweep" in steps:
            (sweep_dir / "results.json").write_text(json.dumps(run_sweep(study, emotion), indent=1))
            print(f"[saved] {emotion} sweep | {time.time() - t0:.0f}s", flush=True)
        sweep = json.loads((sweep_dir / "results.json").read_text())
        if "harvest" in steps:
            units = run_harvest(study, emotion, sweep)
            (describe_dir / "firings.json").write_text(json.dumps([u.model_dump() for u in units], indent=1))
            print(f"[saved] {emotion} harvest of {len(units)} units | {time.time() - t0:.0f}s", flush=True)
        if "report" in steps:
            units = [UnitFirings.model_validate(u) for u in json.loads((describe_dir / "firings.json").read_text())]
            (describe_dir / "units.md").write_text(run_report(study, emotion, units, sweep))
            print(f"[saved] {describe_dir}/units.md | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
