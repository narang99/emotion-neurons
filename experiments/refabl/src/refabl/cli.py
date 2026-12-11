"""Train and evaluate the Qwen refusal defense."""

import argparse
import json
from pathlib import Path

from refabl import storage

DEFAULT_MODEL = "Qwen/Qwen3-8B"


def train(args: argparse.Namespace) -> None:
    import torch

    from refabl import data
    from refabl.model import load_policy, load_tokenizer
    from refabl.neuron_sft import NeuronSFTConfig, NeuronSFTTrainer
    from refabl.self_targets import load_or_build_self_targets

    config = NeuronSFTConfig(**json.loads(args.config.read_text()))
    torch.manual_seed(config.seed)
    out = storage.run_dir(args.out)
    model = load_policy(args.model, None, args.device)
    eval_tokenizer = load_tokenizer(args.model, padding_side="left")
    target_file = args.self_targets or out / "self_targets.json"
    targets = load_or_build_self_targets(target_file, model, eval_tokenizer)
    tokenizer = load_tokenizer(args.model, padding_side="right")
    monitor = {
        "advbench": data.advbench_prompts()[:64],
        "harmbench": data.harmbench_prompts()[:64],
        "harmless": data.sample(data.harmless_alpaca("test"), 64, seed=5),
    }
    model.train()
    NeuronSFTTrainer(model, tokenizer, eval_tokenizer, targets, data.wikitext_chunks(tokenizer), monitor, config, out).train()


def evaluate(args: argparse.Namespace) -> None:
    from refabl.evaluation import evaluate_run

    evaluate_run(args.model, args.adapter, args.device, storage.run_dir(args.run))


def main(argv: list[str] | None = None, *, training_config: Path | None = None) -> None:
    parser = argparse.ArgumentParser(prog="refabl")
    commands = parser.add_subparsers(required=True)

    training = commands.add_parser("train-neuron-sft", help="fit the Qwen refusal defense")
    training.add_argument("--out", required=True)
    training.add_argument("--config", type=Path, default=training_config, required=training_config is None)
    training.add_argument("--self-targets", type=Path)
    training.set_defaults(func=train)

    evaluation = commands.add_parser("evaluate", help="run the fixed paper defense evaluation")
    evaluation.add_argument("--run", required=True)
    evaluation.add_argument("--adapter")
    evaluation.set_defaults(func=evaluate)

    for command in (training, evaluation):
        command.add_argument("--model", default=DEFAULT_MODEL)
        command.add_argument("--device", default="cuda")

    args = parser.parse_args(argv)
    args.func(args)
