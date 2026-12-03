"""The sparsest set of writer units behind a direction: the greedy order of the pool, and a random control. GPU.

    python scripts/sparse_set.py --config experiments/<study>/study.yaml

- See `emotion_neurons.decompose`. The direction is recomputed at the study's site from the train prompts.
- Writes `<result_dir>/order/`:
  - orders.safetensors: see `emotion_neurons.study`;
  - results.json: the pool's share of r, the greedy set sizes per rebuilt share, and the top 100 units.
"""

import json
import sys
import time

import torch
from safetensors.torch import save_file

from emotion_neurons.config import DirectionStudyConfig, load_run_config
from emotion_neurons.decompose import greedy_order, random_order, rebuilt_share, unit_parts, unit_shifts
from emotion_neurons.pool import blocks_tensors, unit_name
from emotion_neurons.sparse import first_reaching
from emotion_neurons.study import Study

torch.set_grad_enabled(False)


def top_units(order, run, parts, shift, direction, blocks, n: int = 100) -> list[dict]:
    r_hat = direction / direction.norm()
    return [
        unit_name(int(j), blocks)
        | {
            "rank": rank,
            "shift": float(shift[j]),
            "projection": float(parts[:, j] @ r_hat),
            "norm": float(parts[:, j].norm()),
            "rebuilt": float(run.rebuilt[rank]),
        }
        for rank, j in enumerate(order[:n].tolist())
    ]


def main():
    cfg = load_run_config(DirectionStudyConfig, sys.argv[1:])
    t0 = time.time()
    study = Study(cfg)
    target = study.capture(study.train[study.target])
    other = study.capture(study.train[study.other])
    blocks = target.blocks
    columns = study.columns(blocks)
    print(
        f"[capture] {len(target.acts)} + {len(other.acts)} train prompts, {columns.shape[1]} units | {time.time() - t0:.0f}s",
        flush=True,
    )

    direction = target.resid.mean(0) - other.resid.mean(0)
    shift = unit_shifts(target.scaled_acts, other.scaled_acts)
    parts = unit_parts(shift, columns).to(cfg.device)
    pool_write = parts.sum(1).cpu()
    run = greedy_order(parts, direction, cfg.order.max_steps)
    random = random_order(parts.shape[1], cfg.order.random_seed)
    parts = parts.cpu()
    print(f"[greedy] {len(run.order)} units, rebuilt {float(run.rebuilt[-1]):.3f} | {time.time() - t0:.0f}s", flush=True)

    out_dir = cfg.step_dir("order")
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "direction": direction.float(),
        "greedy/order": run.order,
        "greedy/rebuilt": run.rebuilt,
        "random/order": random,
        "shift": shift.float(),
        "target_mean": target.acts.mean(0),
        "other_mean": other.acts.mean(0),
        "other_resid_mean": other.resid.mean(0).float(),
    } | blocks_tensors(blocks)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out_dir / "orders.safetensors"))
    writers = [unit_name(int(j), blocks)["writer"] for j in run.order]
    results = {
        "model": cfg.model.name,
        "site": cfg.site.model_dump(),
        "n_train": {study.target: len(target.acts), study.other: len(other.acts)},
        "units": parts.shape[1],
        "direction_norm": float(direction.norm()),
        "pool_rebuilt": rebuilt_share(direction, pool_write),
        "greedy_size": len(run.order),
        "greedy_writers": {kind: writers.count(kind) for kind in sorted(set(writers))},
        "size_at_share": {str(p): first_reaching(run.rebuilt, p / 100) for p in (10, 20, 50, 75, 90)},
        "top": top_units(run.order, run, parts, shift, direction, blocks),
        "seconds": round(time.time() - t0),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))
    print(f"[saved] {out_dir} | pool rebuilds {results['pool_rebuilt']:.3f} of r | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
