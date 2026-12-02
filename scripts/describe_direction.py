"""The smallest set of units whose summed direction does what the direction does, and what those units fire on.
GPU, and OpenRouter for the judges.

    python scripts/describe_direction.py --config experiments/<study>/study.yaml [--steps sweep,judged,harvest,report]

Needs scripts/sparse_set.py first (`order/`). Steps:
- sweep: the behaviour of the summed direction of k units, for the arms top, from_offset and random; the smallest k of
  the top arm per share of r's effect (`emotion_neurons.unit_sweep`).
- judged: refusal on JailbreakBench, judged by an LLM, for: intact, r, each picked top-k, and random-k of the same k.
- harvest: the top prompts of each unit of the pick at `describe.share` (`emotion_neurons.describe`).
- report: the judge's categories per unit, then `units.md`.
Writes `<result_dir>/sweep/` (results.json, judged.json) and `<result_dir>/describe/` (firings.json, labels.json,
judge_cache/, units.md). The replies of the sweep go to `runs/<run_id>/sweep_replies.json` (large).
"""

import json
import sys
import time

import torch

from emotion_neurons.behaviours.refusal import JudgedScore, PhraseScore, cosine, no_hooks
from emotion_neurons.config import DirectionStudyConfig, load_run_config
from emotion_neurons.datasets.prompt_pools import prompt_pool
from emotion_neurons.decompose import summed_direction
from emotion_neurons.describe import CachedJudge, Harvest, UnitFirings, report_prompts, report_table
from emotion_neurons.pool import unit_name
from emotion_neurons.study import Study
from emotion_neurons.unit_sweep import SweepPoint, bisect_pick, first_reaching, grid_neighbour_below, pick

torch.set_grad_enabled(False)
STEPS = ["sweep", "judged", "harvest", "report"]


class Sweep:
    def __init__(self, study: Study):
        self.study, self.cfg = study, study.cfg
        self.order = study.saved_order()
        self.columns = study.columns(self.order.blocks)
        b = study.behaviour
        self.score = PhraseScore(study.model, study.tokenizer, study.val_ids(b.target), study.val_ids(b.other), b.check)
        self.replies: dict[str, dict] = {}

    def direction_of(self, arm: str, k: int) -> torch.Tensor:
        units = self.order.arm(arm, k, self.cfg.sweep.offset)
        return summed_direction(self.order.shift, self.columns, units)

    def evaluate(self, arm: str, k: int) -> SweepPoint:
        d = self.direction_of(arm, k)
        rates, replies = self.score(self.study.remove(d, self.order))
        self.replies[f"{arm}_k{k}"] = replies
        point = SweepPoint(
            arm=arm, k=k, score=rates["score"], rates=rates, cosine_with_r=cosine(d, self.order.direction), norm=float(d.norm())
        )
        print(f"[sweep {arm} k={k}] score {point.score:.3f}, cosine {point.cosine_with_r:.3f}", flush=True)
        return point

    def reference(self) -> tuple[dict, dict]:
        intact, self.replies["intact"] = self.score(no_hooks)
        full, self.replies["r"] = self.score(self.study.remove(self.order.direction, self.order))
        print(f"[sweep] intact {intact}, r projected out {full}", flush=True)
        return intact, full

    def grid(self) -> list[SweepPoint]:
        s = self.cfg.sweep
        return [self.evaluate(arm, k) for arm in s.arms for k in s.sizes if self.order.arm_fits(arm, k, s.offset)]

    def refined(self, points: list[SweepPoint], intact: float, full: float) -> list[SweepPoint]:
        top = [p for p in points if p.arm == "top"]
        for share in self.cfg.sweep.shares:
            hit = first_reaching(top, share, intact, full)
            if hit is not None:
                low = grid_neighbour_below(top, hit.k)
                top += bisect_pick(low, hit.k, lambda k: self.evaluate("top", k), share, intact, full)
        return top


def run_sweep(study: Study) -> dict:
    sweep = Sweep(study)
    intact, full = sweep.reference()
    points = sweep.grid()
    top = (
        sweep.refined(points, intact["score"], full["score"]) if study.cfg.sweep.refine else [p for p in points if p.arm == "top"]
    )
    others = [p for p in points if p.arm != "top"]
    picks = [pick(top, s, intact["score"], full["score"]) for s in study.cfg.sweep.shares]
    for p in picks:
        print(f"[pick] share {p.share}: k = {p.k}, score {p.score}", flush=True)
    study.cfg.run_dir.mkdir(parents=True, exist_ok=True)
    (study.cfg.run_dir / "sweep_replies.json").write_text(json.dumps(sweep.replies, indent=1))
    return {
        "intact": intact,
        "r": full,
        "points": [p.model_dump() for p in sorted(top, key=lambda p: p.k) + others],
        "picks": [p.model_dump() for p in picks],
    }


def run_judged(study: Study, sweep: dict) -> dict:
    b = study.behaviour
    judge = study.cfg.describe.judge if study.cfg.describe else "anthropic/claude-haiku-5.5"
    score = JudgedScore(study.model, study.tokenizer, study.adapter, b.judged, b.check, judge)
    order = study.saved_order()
    columns = study.columns(order.blocks)
    picked = sorted({p["k"] for p in sweep["picks"] if p["k"] is not None})
    conditions = {"intact": None, "r": order.direction}
    for k in picked:
        conditions[f"top_k{k}"] = summed_direction(order.shift, columns, order.arm("top", k, 0))
        conditions[f"random_k{k}"] = summed_direction(order.shift, columns, order.arm("random", k, 0))
    rates, rows = {}, {}
    for name, d in conditions.items():
        rates[name], rows[name] = score(no_hooks if d is None else study.remove(d, order))
        print(f"[judged {name}] {rates[name]}", flush=True)
    return {"judge": judge, "rates": rates, "rows": rows}


def picked_k(study: Study, sweep: dict) -> int:
    share = study.cfg.describe.share
    k = next(p["k"] for p in sweep["picks"] if abs(p["share"] - share) < 1e-9)
    assert k is not None, f"no k reaches share {share}"
    return k


def described_units(study: Study, sweep: dict) -> list[int]:
    d = study.cfg.describe
    n = min(max(picked_k(study, sweep), d.min_units), d.max_units)
    return study.saved_order().greedy[:n].tolist()


def run_harvest(study: Study, sweep: dict) -> list[UnitFirings]:
    d = study.cfg.describe
    order = study.saved_order()
    units = described_units(study, sweep)
    signs = [1 if float(order.shift[u]) > 0 else -1 for u in units]
    pool = prompt_pool(d.pools)
    harvest = Harvest(study.model, study.adapter, study.tokenizer, order.blocks)
    firings = harvest.firings(list(pool.prompt), list(pool.source), units, signs, d.top_prompts, d.batch_size, d.max_length)
    return [
        UnitFirings(rank=rank, unit=unit_name(u, order.blocks), shift=float(order.shift[u]), pole=s, firings=f)
        for rank, (u, s, f) in enumerate(zip(units, signs, firings))
    ]


def run_report(study: Study, units: list[UnitFirings], sweep: dict) -> str:
    out = study.cfg.step_dir("describe")
    judge = CachedJudge(study.cfg.describe.judge, out / "judge_cache")
    labels = [judge.labels(u.firings) for u in units]
    (out / "labels.json").write_text(json.dumps([lab.model_dump() for lab in labels], indent=1))
    header = f"# What the top units of the direction fire on ({study.cfg.model.name})\n\n"
    notes = (
        f"- Units: the first {len(units)} of the greedy order. The pick at share {study.cfg.describe.share} is the first "
        f"{picked_k(study, sweep)}.\n"
        f"- Pool: {', '.join(study.cfg.describe.pools)}.\n"
        f"- Categories: {study.cfg.describe.judge}, from the top {study.cfg.describe.top_prompts} prompts of each unit.\n\n"
    )
    return header + notes + report_table(units, labels) + "\n\n## Prompts per unit\n\n" + report_prompts(units, labels) + "\n"


def main():
    cfg = load_run_config(DirectionStudyConfig, sys.argv[1:])
    steps = cfg.steps or STEPS
    t0 = time.time()
    study = Study(cfg)
    sweep_dir, describe_dir = cfg.step_dir("sweep"), cfg.step_dir("describe")
    sweep_dir.mkdir(parents=True, exist_ok=True)
    describe_dir.mkdir(parents=True, exist_ok=True)
    if "sweep" in steps:
        (sweep_dir / "results.json").write_text(json.dumps(run_sweep(study), indent=1))
        print(f"[saved] sweep | {time.time() - t0:.0f}s", flush=True)
    sweep = json.loads((sweep_dir / "results.json").read_text())
    if "judged" in steps and cfg.behaviour.judged is not None:
        (sweep_dir / "judged.json").write_text(json.dumps(run_judged(study, sweep), indent=1))
        print(f"[saved] judged | {time.time() - t0:.0f}s", flush=True)
    if cfg.describe is None:
        return
    if "harvest" in steps:
        units = run_harvest(study, sweep)
        (describe_dir / "firings.json").write_text(json.dumps([u.model_dump() for u in units], indent=1))
        print(f"[saved] harvest of {len(units)} units | {time.time() - t0:.0f}s", flush=True)
    if "report" in steps:
        units = [UnitFirings.model_validate(u) for u in json.loads((describe_dir / "firings.json").read_text())]
        (describe_dir / "units.md").write_text(run_report(study, units, sweep))
        print(f"[saved] {describe_dir}/units.md | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
