"""Band thresholds per neuron, learned by gradient descent on a frozen model. GPU.

    python scripts/train_bands.py --config experiments/goodfire-learned-thresholds/train_l24_w2.yaml

- See `emotion_neurons.learned_bands`. Needs a poles.py run with the start band and the replacement (e.g. `p50`).
- Writes results/<run_id>/thresholds.safetensors: `lo`, `hi`, `replacement`, `start_lo`, `start_hi` as [layer, neuron]
  and `layers`. `scripts/ablation.py` scores it with `low: lo`, `high: hi`, `replacement: replacement`.
- Training text: general text (`text`), benchmark text, and prompts with replies (`replies`), in any mix.
  - With `replies`, the KL counts at the reply tokens only (`replies.reply_batches`).
  - The active share still counts every real token, prompt included: the band ablates the prompt too when it is scored.
- Writes results/<run_id>/training.json: the config, every step, and how the thresholds moved per layer.
"""

import json
import random
import sys
import time

import torch

from emotion_neurons.ablation import ReadBatch, load_poles, text_batches
from emotion_neurons.benchmarks.train_text import benchmark_windows
from emotion_neurons.config import BandTrainingRunConfig, load_run_config
from emotion_neurons.learned_bands import LearnedBands, save_thresholds, summary, train
from emotion_neurons.models import adapter_for
from emotion_neurons.poles import collect_windows
from emotion_neurons.replies import ReplySet, reply_batches


def text_windows_batches(cfg: BandTrainingRunConfig, tokenizer, device) -> list[ReadBatch]:
    """General text (and benchmark text), shuffled as windows: the order of every run before `replies` existed."""
    windows = collect_windows(cfg.text, tokenizer)
    if cfg.benchmark_text is not None:
        windows += benchmark_windows(cfg.benchmark_text, tokenizer, cfg.text.window, cfg.text.min_window)
    random.Random(cfg.seed).shuffle(windows)
    return list(text_batches(windows, tokenizer.pad_token_id, cfg.text.batch_size, cfg.text.skip_first, device))


def training_batches(cfg: BandTrainingRunConfig, tokenizer, device) -> list[ReadBatch]:
    """Replies are batched apart, since their read positions differ; with both kinds, the batches are shuffled."""
    batches = [] if cfg.text is None else text_windows_batches(cfg, tokenizer, device)
    if cfg.replies is None:
        return batches
    items = ReplySet.load(cfg.replies.path).items
    random.Random(cfg.seed).shuffle(items)
    batches += list(reply_batches(items, tokenizer.pad_token_id, cfg.replies.batch_size, device)) * cfg.replies.repeat
    if cfg.text is not None:
        random.Random(cfg.seed).shuffle(batches)
    print(f"[replies] {len(items)} items, {sum(len(i.reply_ids) for i in items)} reply tokens", flush=True)
    return batches


def main():
    cfg = load_run_config(BandTrainingRunConfig, sys.argv[1:])
    t0 = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    layers = cfg.training.layers(model.config.num_hidden_layers)
    poles = load_poles(cfg.thresholds, cfg.low, cfg.high, model.device, cfg.replacement)
    bands = LearnedBands(poles, layers, cfg.training.eps).to(model.device)

    batches = training_batches(cfg, tokenizer, model.device)
    steps = train(model, adapter, bands, batches, cfg.training)

    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    save_thresholds(bands, cfg.result_dir / "thresholds.safetensors")
    out = {
        "model": cfg.model.name,
        "thresholds": str(cfg.thresholds),
        "start_band": [cfg.low, cfg.high],
        "replacement": cfg.replacement,
        "training": cfg.training.model_dump(),
        "benchmark_text": None if cfg.benchmark_text is None else cfg.benchmark_text.model_dump(),
        "replies": None if cfg.replies is None else cfg.replies.model_dump(mode="json"),
        "layers": layers,
        "seconds": time.time() - t0,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
        "bands": [b.model_dump() for b in summary(bands)],
        "steps": [s.model_dump() for s in steps],
    }
    (cfg.result_dir / "training.json").write_text(json.dumps(out, indent=1))
    for b in out["bands"]:
        print(
            f"[bands] layer {b['layer']}: never ablated {b['never_ablated']}, "
            f"d_lo {b['low_offset_quantiles']}, d_hi {b['high_offset_quantiles']}"
        )
    print(f"[saved] {cfg.result_dir}/thresholds.safetensors")
    print(f"[total] {time.time() - t0:.0f}s, peak {out['peak_memory_gb']}")


if __name__ == "__main__":
    main()
