"""Benchmark accuracy of the intact model and with the first k units of an order ablated. GPU.

    python scripts/set_benchmarks.py --config experiments/refusal-multi-position/benchmarks.yaml

- An arm is the first k units of one order (direction_sets.py output, or a merged order), each set to its
  replacement (e.g. p50 over general text) at every position, prompt and generated tokens (`ablation.SetAblation`).
- A direction arm projects a direction out of the residual stream at every layer's input and every attention and
  MLP output (`directions.ablation_hooks`), the directional ablation of Arditi et al. 2024.
- Same benchmarks and records as `benchmarks.py`: changes are paired against the intact model on the same items.
- Writes results/<run_id>/intact.json and results/<run_id>/arms/<arm>_k<size>.json, one file per arm as it ends.
  - An existing file is skipped, so a rerun resumes, and an intact.json copied in from a run on the same items is reused.
- GSM8K replies go to runs/<run_id>/replies/<arm>.json (large, not committed).
"""

import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from emotion_neurons.ablation import set_ablation
from emotion_neurons.benchmarks import benchmark_for
from emotion_neurons.benchmarks.records import ArmRecord, arm_record, run_benchmarks, save_replies, summary_lines
from emotion_neurons.config import SetBenchmarkRunConfig, load_run_config
from emotion_neurons.directions import ablation_hooks, hooked
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import pool_replacement, stored_blocks

torch.set_grad_enabled(False)


def unit_direction(path: Path, model) -> torch.Tensor:
    vector = load_file(str(path))["direction"].to(model.device, model.dtype)
    return vector / vector.norm()


def record_arm(cfg: SetBenchmarkRunConfig, path: Path, slug: str, scores, intact: ArmRecord) -> None:
    r = arm_record(slug, None, scores, intact)
    path.write_text(r.model_dump_json(indent=1))
    save_replies(cfg.run_dir, slug, scores)
    print("\n".join(summary_lines(r)))


def main():
    cfg = load_run_config(SetBenchmarkRunConfig, sys.argv[1:])
    t0 = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    benches = [benchmark_for(b) for b in cfg.benchmarks]
    for bench in benches:
        bench.prepare(tokenizer)

    arms_dir = cfg.result_dir / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)
    intact_path = cfg.result_dir / "intact.json"
    if intact_path.exists():
        intact = ArmRecord.model_validate_json(intact_path.read_text())
    else:
        scores = run_benchmarks(model, tokenizer, benches)
        intact = arm_record("intact", None, scores, None)
        intact_path.write_text(intact.model_dump_json(indent=1))
        save_replies(cfg.run_dir, "intact", scores)
    print("\n".join(summary_lines(intact)), flush=True)

    for name, path in cfg.directions.items():
        out = arms_dir / f"{name}.json"
        if out.exists():
            print(f"[skip] {name}: done")
            continue
        unit = unit_direction(path, model)
        with hooked(ablation_hooks(model, unit)):
            scores = run_benchmarks(model, tokenizer, benches)
        record_arm(cfg, out, name, scores, intact)
        print(f"[elapsed] {time.time() - t0:.0f}s", flush=True)

    for name, arm in cfg.arms.items():
        orders = load_file(str(arm.orders))
        blocks = stored_blocks(orders)
        assert blocks is not None, f"{arm.orders} has no pool layout"
        order = orders[f"{arm.order_name}/order"]
        replacement = pool_replacement(cfg.means, blocks)
        for size in arm.sizes:
            slug = f"{name}_k{size}"
            path = arms_dir / f"{slug}.json"
            if path.exists():
                print(f"[skip] {slug}: done")
                continue
            assert size <= len(order), f"{name} has {len(order)} units, {size} wanted"
            with set_ablation(order[:size], blocks, replacement).applied(model, adapter):
                scores = run_benchmarks(model, tokenizer, benches)
            record_arm(cfg, path, slug, scores, intact)
            print(f"[elapsed] {time.time() - t0:.0f}s", flush=True)

    print(f"[total] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
