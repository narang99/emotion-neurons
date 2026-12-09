"""Capability under the main arms: MMLU, ARC-Challenge, GSM8K and wikitext perplexity. GPU, Colab.

    python experiments/refusal-direction-dissection/capability.py --config experiments/refusal-direction-dissection/qwen3.yaml

- The benchmarks, item samples and perplexity windows of `refusal-qwen3-capability/run.py`, imported from it.
- Arms: `intact`, `r`, `d`, `d_minus_r`, `random_cos_s0` to `random_cos_s2`, each projected out at every layer and token.
  - Directions come from runs/refusal-direction-dissection/<tag>/directions.safetensors, written by `run.py`.
  - Qwen3: `intact`, `r` and `d` are the arms `intact`, `r`, `top10_direction` of `refusal-qwen3-capability`, built
    the same way, so their score files are copied, not run again.
- Writes `capability_<tag>/scores_<arm>.json` here. A rerun skips arms already written.
"""

import argparse
import importlib.util
import math
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from emotion_neurons.benchmarks import benchmark_for
from emotion_neurons.benchmarks.multiple_choice import MultipleChoice
from emotion_neurons.benchmarks.records import arm_record, run_benchmarks, save_replies
from emotion_neurons.config import Arc, DissectionConfig, Gsm8k, HFModel, Mmlu
from emotion_neurons.directions import ablation_hooks, hooked
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-direction-dissection")
EARLIER = HERE.parent / "refusal-qwen3-capability"
ARMS = ("intact", "r", "d", "d_minus_r", "random_cos_s0", "random_cos_s1", "random_cos_s2")
EARLIER_ARMS = {"intact": "intact", "r": "r", "d": "top10_direction"}


def earlier_capability():
    spec = importlib.util.spec_from_file_location("earlier_capability", EARLIER / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = DissectionConfig.model_validate(yaml.safe_load(args.config.read_text()))
    cap = earlier_capability()
    out = HERE / f"capability_{cfg.tag}"
    out.mkdir(exist_ok=True)
    if cfg.tag == "qwen3":
        for arm, old in EARLIER_ARMS.items():
            if not (out / f"scores_{arm}.json").exists():
                shutil.copy(EARLIER / f"scores_{old}.json", out / f"scores_{arm}.json")

    t0 = time.time()
    adapter = adapter_for(HFModel(name=cfg.model))
    model, tokenizer = adapter.load("cuda")
    benches = [
        MultipleChoice("mmlu", cap.stratified_mmlu, Mmlu(batch_size=16)),
        benchmark_for(Arc(subset="challenge", batch_size=16)),
        benchmark_for(Gsm8k(n_items=300, seed=cap.SEED, batch_size=16)),
    ]
    for bench in benches:
        bench.prepare(tokenizer)
    windows = cap.wikitext_windows(tokenizer)
    directions = load_file(str(RUNS / cfg.tag / "directions.safetensors"))

    def context(arm: str):
        if arm == "intact":
            return nullcontext()
        v = directions[arm]
        return hooked(ablation_hooks(model, (v / v.norm()).to(model.device, model.dtype)))

    intact = None
    for arm in ARMS:
        path = out / f"scores_{arm}.json"
        if not path.exists():
            with context(arm):
                scores = run_benchmarks(model, tokenizer, benches)
                ppl = cap.perplexity(model, windows)
            record = arm_record(arm, None, scores, intact)
            path.write_text(cap.ArmScores(record=record, perplexity=ppl).model_dump_json(indent=1) + "\n")
            save_replies(RUNS / cfg.tag / "capability", arm, scores)
            print(f"[{arm}] ppl {math.exp(ppl.mean_nll):.3f} {time.time() - t0:.0f}s", flush=True)
        if arm == "intact":
            intact = cap.ArmScores.model_validate_json(path.read_text()).record
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
