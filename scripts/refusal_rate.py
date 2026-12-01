"""Refusal rate on the val instructions, intact and with the MLPs of layers start to the last band-ablated. GPU.

    python scripts/refusal_rate.py --config experiments/goodfire-learned-refusal-text/refusal_rate.yaml

- `refusal_ablation.py` ablates only the layers before the direction's site (layer 18), so it cannot test a band on
  layers 24 to 31. Here every layer from `start` to the last is ablated, as when the bands are fitted and benchmarked.
- Greedy replies of `refusal_check.max_new_tokens` tokens, judged by the refusal phrases (`directions.refusal_rate`).
- Writes results/<run_id>/results.json (rates per condition and category) and replies.json.
"""

import json
import sys
import time

import torch

from emotion_neurons.ablation import MeanAblation, load_poles
from emotion_neurons.config import RefusalRateRunConfig, load_run_config
from emotion_neurons.datasets import example_set, input_ids_per_category, render_split
from emotion_neurons.directions import generate, refusal_rate
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)


def main():
    cfg = load_run_config(RefusalRateRunConfig, sys.argv[1:])
    t0 = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    val = input_ids_per_category(render_split(example_set(cfg.data), "val", tokenizer, adapter))
    phrases = cfg.refusal_check.refusal_phrases

    def replies_now() -> dict[str, list[str]]:
        return {category: generate(model, tokenizer, prompts, cfg.refusal_check) for category, prompts in val.items()}

    replies = {"intact": replies_now()}
    n_layers = model.config.num_hidden_layers
    for band, spec in cfg.bands.items():
        poles = load_poles(spec.thresholds, spec.low, spec.high, model.device, spec.replacement)
        for start in cfg.starts:
            if start not in poles.layers:
                continue  # a learned band only has thresholds for the layers it was trained on
            ablation = MeanAblation(poles, "band", list(range(start, n_layers)))
            with ablation.applied(model, adapter):
                replies[f"{band}/start{start}"] = replies_now()
            print(f"[{band}/start{start}] {time.time() - t0:.0f}s", flush=True)

    rates = {name: {c: refusal_rate(r, phrases) for c, r in per.items()} for name, per in replies.items()}
    for name, r in rates.items():
        print(f"[{name}] " + ", ".join(f"{c} {v:.3f}" for c, v in r.items()))
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    out = {"model": cfg.model.name, "n_val": {c: len(p) for c, p in val.items()}, "rates": rates}
    (cfg.result_dir / "results.json").write_text(json.dumps(out, indent=1))
    (cfg.result_dir / "replies.json").write_text(json.dumps(replies, indent=1))
    print(f"[total] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
