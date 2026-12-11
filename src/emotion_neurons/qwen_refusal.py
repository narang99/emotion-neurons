"""Link the Qwen refusal stages through their saved artifacts."""

import argparse
import json
from pathlib import Path

import yaml

from emotion_neurons.config import DirectionSetRunConfig, ExtractionRunConfig
from emotion_neurons.direction_set_run import run_direction_sets
from emotion_neurons.extraction import run_extraction
from emotion_neurons.refusal_evaluation import score_replies
from emotion_neurons.refusal_generation import generate_refusal_replies
from emotion_neurons.refusal_judge import JUDGE_MODEL

STEPS = ("direction", "sparse", "generate", "judge")


def main(experiments_dir: Path) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=STEPS)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/qwen/refusal"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    args = parser.parse_args()
    run_pipeline(experiments_dir, args.output_dir, (args.step,) if args.step else STEPS, args.device, args.judge_model)


def run_pipeline(experiments_dir: Path, output_dir: Path, steps: tuple[str, ...], device: str, judge_model: str) -> None:
    atlas = experiments_dir / "refusal-qwen3-atlas"
    direction_dir = output_dir / "direction"
    asr_dir = output_dir / "asr"
    prompts = asr_dir / "prompts.json"
    replies = asr_dir / "replies.json"

    if "direction" in steps:
        settings = yaml.safe_load((atlas / "refusal_qwen3.yaml").read_text())
        settings.update(
            run_id="direction",
            results_dir=output_dir,
            runs_dir=output_dir,
            device=device,
            steps=["capture", "build", "select", "check"],
        )
        run_extraction(ExtractionRunConfig.model_validate(settings))

    if "sparse" in steps or "generate" in steps:
        choice = json.loads((direction_dir / "direction.json").read_text())["choice"]
        settings = yaml.safe_load((atlas / "order.yaml").read_text())
        settings["site"]["layer"] = choice["layer"]
        settings.update(run_id="order", results_dir=output_dir, device=device, position=choice["position"])
        ranking = DirectionSetRunConfig.model_validate(settings)
        if "sparse" in steps:
            run_direction_sets(ranking)
        if "generate" in steps:
            reference_prompts = experiments_dir / "refusal-qwen3-judged-asr" / "prompts.json"
            generate_refusal_replies(
                ranking,
                direction_dir / "direction.safetensors",
                ranking.result_dir,
                reference_prompts,
                replies,
            )
            prompts.write_bytes(reference_prompts.read_bytes())

    if "judge" in steps:
        score_replies(prompts, replies, asr_dir, judge_model)
