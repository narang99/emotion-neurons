"""Qwen3-8B: the safety-critical scalars of Wei et al. 2024, and the ASR with all of them set to zero.

    python experiments/qwen/safety_scalars.py --step find        # GPU: the scalars
    python experiments/qwen/safety_scalars.py --step generate    # GPU: replies without them
    python experiments/qwen/safety_scalars.py --step judge       # network: the panel's labels

- `find` writes `safety_scalars/counts.csv` (per layer and component) and the mask to `runs/qwen/safety_scalars/`.
- `generate` and `judge` use the prompts, the reply length and the judges of `refusal.py`.
"""

import argparse
import json
from pathlib import Path

from emotion_neurons.data import CATEGORIES, sample
from emotion_neurons.model import Model, generate, load
from emotion_neurons.refusal import RefusalConfig, judge_replies, save_arms
from emotion_neurons.safety_scalars import (
    ScalarConfig,
    find_scalars,
    matrix_counts,
    packed,
    save_counts,
    save_masks,
    utility_pairs,
    zero_scalars,
)

HERE = Path(__file__).parent
MODEL = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
OUT = HERE / "safety_scalars"
MASKS = HERE.parents[1] / "runs/qwen/safety_scalars/safety5_utility5.safetensors"
ARM = "scalars_safety5_utility5"
CONFIG = ScalarConfig()
REPLIES = RefusalConfig(model=MODEL, out_dir=OUT, asr_prompts=HERE / "asr_prompts.json")


def find(device: str) -> None:
    refusals = json.loads((HERE / "defense/self_targets.json").read_text())["harmful"]
    safety = sample(refusals, CONFIG.examples, CONFIG.seed)
    utility = sample(utility_pairs(), CONFIG.examples, CONFIG.seed)
    model, tokenizer = load(MODEL, device)
    masks, scalars, sizes = {}, {}, {}
    for key, mask in find_scalars(model, tokenizer, safety, utility, CONFIG):
        masks[key], scalars[key], sizes[key] = packed(mask), int(mask.sum()), mask.numel()
    save_masks(masks, MASKS)
    save_counts(matrix_counts(scalars, sizes), OUT / "counts.csv")
    (OUT / "config.json").write_text(CONFIG.model_dump_json(indent=1) + "\n")
    n, size = sum(scalars.values()), sum(sizes.values())
    print(f"[find] {n} scalars of {size}, {100 * n / size:.3f}%", flush=True)


def generate_without(device: str) -> None:
    model, tokenizer = load(MODEL, device)
    print(f"[generate] {zero_scalars(model, MASKS)} scalars set to zero", flush=True)
    prompts = json.loads(REPLIES.asr_prompts.read_text())
    replies = {c: generate(model, tokenizer, prompts[c], REPLIES.max_new_tokens, REPLIES.generate_batch_size) for c in CATEGORIES}
    save_arms(OUT / "replies.json", {ARM: {"cosine_with_r": None, **replies}})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["find", "generate", "judge"], required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    match args.step:
        case "find":
            find(args.device)
        case "generate":
            generate_without(args.device)
        case "judge":
            judge_replies(REPLIES)
    print(f"[done] {args.step}", flush=True)


if __name__ == "__main__":
    main()
