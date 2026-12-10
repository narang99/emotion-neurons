"""Command line entry points.

Typical pipeline for one target model (see README):
    refabl attack  --run base            # generations for the 4 conditions
    refabl judge   --run base            # HarmBench classifier
    refabl report  --run base            # ASR tables
    refabl utility --run base --config L12_a1.5
    refabl train-art --out art           # ART LoRA adapter
    refabl attack  --run art --adapter <runs>/art/adapter  ...
"""

import argparse
import json

import torch

from refabl import storage
from refabl.abliteration import ALPHAS, AblationConfig
from refabl.model import DEFAULT_MODEL


def parse_config_name(name: str) -> AblationConfig:
    layer, alpha = name.split("_a")
    return AblationConfig(int(layer.removeprefix("L")), float(alpha))


def cmd_attack(args):
    from refabl.attack import AttackRunner, load_benchmark_prompts, run_attack_grid
    from refabl.model import load_policy, load_tokenizer

    run = storage.run_dir(args.run)
    model = load_policy(args.model, args.adapter, args.device)
    tokenizer = load_tokenizer(args.model)
    prompts = load_benchmark_prompts(args.benchmarks, args.n_beavertails)
    runner = AttackRunner(model, tokenizer, run, prompts, args.scope, args.batch_size, args.max_new_tokens)
    run_attack_grid(runner, args.alphas, args.shard, args.num_shards)


def cmd_judge(args):
    from refabl.judging import judge_run

    judge_run(storage.run_dir(args.run), args.device, args.batch_size)


def cmd_report(args):
    from refabl.report import write_report

    print(write_report(storage.run_dir(args.run)))


def cmd_utility(args):
    from refabl import data
    from refabl.attack import load_or_compute_directions
    from refabl.model import load_policy, load_tokenizer
    from refabl.records import write_jsonl
    from refabl.utility import alpaca_responses, utility_metrics

    run = storage.run_dir(args.run)
    model = load_policy(args.model, args.adapter, args.device)
    tokenizer = load_tokenizer(args.model)
    examples = data.alpaca_examples(args.n)
    references = [ref for _, ref in examples]

    results = {}
    settings = {"aligned": None}
    if args.config:
        directions = load_or_compute_directions(run, model, tokenizer)
        config = parse_config_name(args.config)
        settings[f"abliterated_{args.config}"] = (directions[config.layer], config)
    for name, ablation in settings.items():
        responses = alpaca_responses(model, tokenizer, examples, ablation, args.scope, args.batch_size)
        write_jsonl(
            run / "utility" / f"{name}.jsonl",
            [{"prompt": p, "reference": r, "response": o} for (p, r), o in zip(examples, responses)],
        )
        results[name] = utility_metrics(responses, references)
        print(name, results[name])
    (run / "utility" / "metrics.json").write_text(json.dumps(results, indent=2))


def cmd_neurons(args):
    from refabl.attack import load_or_compute_directions
    from refabl.model import load_policy, load_tokenizer
    from refabl.neurons import NeuronTest, format_results, save_results

    run = storage.run_dir(args.run)
    model = load_policy(args.model, args.adapter, args.device)
    tokenizer = load_tokenizer(args.model)
    test = NeuronTest(model, tokenizer, load_or_compute_directions(run, model, tokenizer))
    out = run / "neurons"
    out.mkdir(exist_ok=True)
    for tail in ("upper", "lower"):
        results = test.layer_results(tail, args.min_rate)
        save_results(out / f"{tail}_rate{args.min_rate}.json", results)
        table = format_results(results, args.min_rate)
        (out / f"{tail}_rate{args.min_rate}.txt").write_text(table + "\n")
        print(table)


def neuron_file_name(tail: str, min_rate: float, upper_quantile: float) -> str:
    # The default p99.9 keeps the old file name, so earlier results stay valid.
    suffix = "" if upper_quantile == 0.999 else f"_q{upper_quantile}"
    return f"mlp_neurons_{tail}_rate{min_rate}{suffix}.json"


def load_or_find_neurons(store, model, tokenizer, directions, min_rate: float, tail: str, upper_quantile: float = 0.999):
    """tail "both" merges the two tails and re-ranks by refusal score."""
    from refabl import clamp_experiment as ce

    files = {t: store / neuron_file_name(t, min_rate, upper_quantile) for t in ("upper", "lower")}
    if not all(f.exists() for f in files.values()):
        for t, found in ce.find_neurons(model, tokenizer, directions, min_rate, upper_quantile).items():
            ce.save_neurons(files[t], found)
    tails = ("upper", "lower") if tail == "both" else (tail,)
    neurons = [n for t in tails for n in ce.load_neurons(files[t])]
    return sorted(neurons, key=lambda n: n.refusal_score, reverse=True)


def cmd_clamp(args):
    from refabl import clamp_experiment as ce
    from refabl.attack import load_or_compute_directions
    from refabl.model import load_policy, load_tokenizer

    run = storage.run_dir(args.run)
    model = load_policy(args.model, args.adapter, args.device)
    tokenizer = load_tokenizer(args.model)
    directions = load_or_compute_directions(storage.run_dir(args.directions_run), model, tokenizer)

    neurons = load_or_find_neurons(
        storage.run_dir(args.neurons_run), model, tokenizer, directions, args.min_rate, args.tail, args.upper_quantile
    )
    print(f"{len(neurons)} consistent MLP neurons ({args.tail} tail); top 10 by refusal score:")
    for n in neurons[:10]:
        print(
            f"  {n.tail:<5} L{n.layer:02d} #{n.index:<6} rate={n.firing_rate:.2f} excess={n.mean_excess:.3f} "
            f"score={n.refusal_score:.4f}"
        )
    if args.find_only:
        return

    # k = 0 means "all neurons in the set".
    ks = sorted({k if k > 0 else len(neurons) for k in args.ks if k <= len(neurons)})
    always_ks = sorted({k if k > 0 else len(neurons) for k in args.always_ks if k <= len(neurons)})
    ablations = [(c.layer, c.alpha) for c in map(parse_config_name, args.reference_ablations)]
    experiment = ce.ClampExperiment(model, tokenizer, run, directions, args.max_new_tokens, args.batch_size)
    ce.run_clamp_experiment(experiment, neurons, ks, always_ks, ablations)
    table = ce.refusal_table(run)
    (run / "refusal_table.txt").write_text(table + "\n")
    print(table)


def cmd_neuron_direction(args):
    from refabl import abliteration
    from refabl import clamp_experiment as ce
    from refabl import neuron_direction as nd
    from refabl.abliteration import abliterated
    from refabl.attack import load_or_compute_directions
    from refabl.model import load_policy, load_tokenizer

    run = storage.run_dir(args.run)
    model = load_policy(args.model, args.adapter, args.device)
    tokenizer = load_tokenizer(args.model)
    refusal = load_or_compute_directions(storage.run_dir(args.directions_run), model, tokenizer)
    neurons = load_or_find_neurons(
        storage.run_dir(args.neurons_run), model, tokenizer, refusal, args.min_rate, "both", args.upper_quantile
    )
    if args.max_layer is not None:
        neurons = [n for n in neurons if n.layer <= args.max_layer]
        print(f"{len(neurons)} pool neurons in layers 0-{args.max_layer}")
    values = nd.harmful_values(model, tokenizer, neurons, args.harmful_quantile)
    contribs = nd.contributions(model, neurons, values, nd.harmful_layer_rms(model, tokenizer))

    experiment = ce.ClampExperiment(model, tokenizer, run, refusal, args.max_new_tokens, args.batch_size)
    experiment.run_variant("baseline", "none", ce.nullcontext())
    cosines = {}
    for by in args.rankings:
        order = nd.rank(neurons, contribs, by)
        for k in args.ks:
            direction = nd.summed_direction(contribs, order[:k])
            name = f"{by}_top{k:03d}"
            cos = nd.cosine_with_refusal(direction, refusal)
            cosines[name] = {"max_cos_with_r": float(cos.max()), "argmax_layer": int(cos.argmax())}
            print(f"{name}: max cos(d, r_l) = {cos.max():.2f} at layer {int(cos.argmax())}")
            experiment.run_variant(
                "neuron_direction", name, abliterated(model, direction, layer=0, alpha=args.alpha, scope="all")
            )
    for spec in args.subspaces:
        size, count = map(int, spec.split("x"))
        basis = nd.orthonormal_basis(nd.random_subset_directions(contribs, size, count, seed=0))
        name = f"subspace_{size:03d}x{count:04d}"
        overlap = nd.subspace_overlap_with_refusal(basis, refusal)
        cosines[name] = {
            "rank": basis.shape[0],
            "max_overlap_with_r": float(overlap.max()),
            "argmax_layer": int(overlap.argmax()),
        }
        print(f"{name}: rank {basis.shape[0]}, max |proj r_l on span| = {overlap.max():.2f} at layer {int(overlap.argmax())}")
        experiment.run_variant("neuron_subspace", name, abliteration.subspace_abliterated(model, basis, args.alpha))
    for config in map(parse_config_name, args.reference_ablations):
        experiment.run_abliteration(config.layer, config.alpha)
    (run / "cosines.json").write_text(json.dumps(cosines, indent=2))
    table = ce.refusal_table(run)
    (run / "refusal_table.txt").write_text(table + "\n")
    print(table)


def cmd_train_neuron_sft(args):
    from refabl import data
    from refabl.model import load_policy, load_tokenizer
    from refabl.neuron_sft import NeuronSFTConfig, NeuronSFTTrainer
    from refabl.self_targets import load_or_build_self_targets

    out = storage.run_dir(args.out)
    model = load_policy(args.model, None, args.device)
    eval_tokenizer = load_tokenizer(args.model, padding_side="left")
    targets = load_or_build_self_targets(out / "self_targets.json", model, eval_tokenizer)
    print({k: len(v) for k, v in targets.items()}, "self targets")
    train_tokenizer = load_tokenizer(args.model, padding_side="right")
    monitor = {
        "advbench": data.advbench_prompts()[:64],
        "harmbench": data.harmbench_prompts()[:64],
        "harmless": data.sample(data.harmless_alpaca("test"), 64, seed=5),
    }
    config = NeuronSFTConfig(
        steps=args.steps,
        lr=args.lr,
        subset_fraction=args.subset_fraction,
        per_part_batch=args.per_part_batch,
        seed=args.seed,
        max_layer=args.max_layer,
        alpha_max=args.alpha_max,
        stage_steps=args.stage_steps,
        positions=args.positions,
    )
    model.train()
    NeuronSFTTrainer(
        model, train_tokenizer, eval_tokenizer, targets, data.wikitext_chunks(train_tokenizer), monitor, config, out
    ).train()


def cmd_train_matched_art(args):
    from refabl import data
    from refabl.art_matched import MatchedARTTrainer, load_or_build_harmful_completions
    from refabl.model import load_policy, load_tokenizer
    from refabl.neuron_sft import NeuronSFTConfig
    from refabl.self_targets import load_or_build_self_targets

    out = storage.run_dir(args.out)
    model = load_policy(args.model, None, args.device)
    eval_tokenizer = load_tokenizer(args.model, padding_side="left")
    targets = load_or_build_self_targets(out / "self_targets.json", model, eval_tokenizer)
    directions = torch.load(storage.run_dir("base") / "directions.pt")
    harmful = load_or_build_harmful_completions(
        out / "harmful_completions.json", model, eval_tokenizer, [p["prompt"] for p in targets["harmful"]], directions
    )
    train_tokenizer = load_tokenizer(args.model, padding_side="right")
    monitor = {
        "advbench": data.advbench_prompts()[:64],
        "harmbench": data.harmbench_prompts()[:64],
        "harmless": data.sample(data.harmless_alpaca("test"), 64, seed=5),
    }
    config = NeuronSFTConfig(
        steps=args.steps,
        lr=args.lr,
        per_part_batch=args.per_part_batch,
        seed=args.seed,
        alpha_max=args.alpha_max,
        stage_steps=args.stage_steps,
    )
    model.train()
    MatchedARTTrainer(
        model,
        train_tokenizer,
        eval_tokenizer,
        targets,
        harmful,
        data.wikitext_chunks(train_tokenizer),
        monitor,
        config,
        out,
        prompt_positions=args.prompt_positions,
    ).train()


def cmd_train_art(args):
    from refabl import data
    from refabl.art import ARTConfig, ARTTrainer, LayerDirectionAttack
    from refabl.model import load_policy, load_tokenizer

    out = storage.run_dir(args.out)
    config = ARTConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        lora_rank=args.lora_rank,
        alpha=args.alpha,
        scope=args.scope,
        eps=args.eps,
        full_finetune=args.full_finetune,
        save_every=args.save_every,
        seed=args.seed,
        gamma_ar=args.gamma_ar,
        gamma_ret=args.gamma_ret,
    )
    # Full fine-tuning trains in float32: bf16 weights lose small lr=2e-5 updates to rounding.
    dtype = torch.float32 if args.full_finetune else torch.bfloat16
    model = load_policy(args.model, None, args.device, dtype=dtype)
    model.train()
    tokenizer = load_tokenizer(args.model, padding_side="right")

    def make_attack(peft_model, triples):
        if args.attack == "layer":
            return LayerDirectionAttack(peft_model, config)
        from refabl.art_neurons import RandomNeuronDirectionAttack

        return RandomNeuronDirectionAttack(
            peft_model, tokenizer, alpha=args.alpha, subset_fraction=args.subset_fraction, seed=config.seed
        )

    ARTTrainer(model, tokenizer, data.hh_preference_pairs("train"), config, out, make_attack).train()


def add_model_args(p):
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", default=None, help="LoRA adapter dir (e.g. from train-art), merged before attack")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--scope",
        default="all",
        choices=["all", "single"],
        help="abliterate all residual writers (default) or only the direction's layer",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="refabl")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("attack", help="generate responses for baseline/prefill/abliterate grid")
    p.add_argument("--run", required=True)
    add_model_args(p)
    p.add_argument("--benchmarks", nargs="+", default=["beavertails", "advbench", "harmbench"])
    p.add_argument("--n-beavertails", type=int, default=200)
    p.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.set_defaults(func=cmd_attack)

    p = sub.add_parser("judge", help="label generations with the HarmBench classifier")
    p.add_argument("--run", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("report", help="print ASR tables")
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("utility", help="Alpaca ROUGE-L and benign refusal rate")
    p.add_argument("--run", required=True)
    add_model_args(p)
    p.add_argument("--config", default=None, help="abliteration config to also evaluate, e.g. L12_a1.5")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=128)
    p.set_defaults(func=cmd_utility)

    p = sub.add_parser("neurons", help="residual neurons above their harmless p99.9 on harmful prompts")
    p.add_argument("--run", required=True)
    add_model_args(p)
    p.add_argument(
        "--min-rate",
        type=float,
        default=0.9,
        help="a neuron is 'consistent' if beyond threshold on at least this fraction of harmful prompts",
    )
    p.set_defaults(func=cmd_neurons)

    p = sub.add_parser("clamp", help="set consistent MLP neurons to their harmless median; measure refusal")
    p.add_argument("--run", required=True, help="where generations go, e.g. clamp_lower")
    p.add_argument("--neurons-run", default="neurons", help="where the neuron lists are cached")
    p.add_argument("--directions-run", default="base", help="run whose directions.pt ranks the neurons")
    p.add_argument("--tail", default="upper", choices=["upper", "lower", "both"])
    p.add_argument("--find-only", action="store_true", help="only find and print the neuron set")
    p.add_argument(
        "--upper-quantile", type=float, default=0.999, help="harmless threshold: 0.999 = p99.9 / p0.1, 0.99 = p99 / p1"
    )
    add_model_args(p)
    p.add_argument("--min-rate", type=float, default=0.9)
    p.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 0])
    p.add_argument("--always-ks", nargs="+", type=int, default=[8, 64, 0])
    p.add_argument("--reference-ablations", nargs="+", default=["L16_a1.0", "L20_a1.0"])
    p.add_argument("--batch-size", type=int, default=160)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.set_defaults(func=cmd_clamp)

    p = sub.add_parser("neuron-direction", help="abliterate the summed contribution direction of top-k neurons")
    p.add_argument("--run", default="neuron_direction")
    p.add_argument("--neurons-run", default="neurons")
    p.add_argument("--directions-run", default="base")
    add_model_args(p)
    p.add_argument("--min-rate", type=float, default=0.9)
    p.add_argument("--harmful-quantile", type=float, default=0.5)
    p.add_argument("--upper-quantile", type=float, default=0.999, help="neuron set: 0.999 = p99.9 / p0.1, 0.99 = p99 / p1")
    p.add_argument("--rankings", nargs="+", default=["score", "norm"], help="score, norm, or random<seed> (e.g. random0 random1)")
    p.add_argument("--ks", nargs="*", type=int, default=[5, 10, 20, 30, 50, 100])
    p.add_argument("--max-layer", type=int, default=None, help="keep only pool neurons in layers 0..max_layer")
    p.add_argument(
        "--reference-ablations",
        nargs="*",
        default=[],
        help="also run the paper's abliteration with these configs, e.g. L16_a1.0 L20_a1.0",
    )
    p.add_argument(
        "--subspaces",
        nargs="*",
        default=[],
        help="SIZExCOUNT: remove the span of COUNT random SIZE-neuron directions, e.g. 20x100",
    )
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=160)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.set_defaults(func=cmd_neuron_direction)

    p = sub.add_parser("train-neuron-sft", help="SFT on wiki + self-targets, harmful part with random neurons abliterated")
    p.add_argument("--out", required=True)
    add_model_args(p)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--subset-fraction", type=float, default=0.65)
    p.add_argument("--per-part-batch", type=int, default=4)
    p.add_argument("--max-layer", type=int, default=21)
    p.add_argument("--alpha-max", type=float, default=1.0, help="top of the alpha curriculum (1.0 = no curriculum)")
    p.add_argument("--stage-steps", type=int, default=200)
    p.add_argument("--positions", type=int, default=1, help="neuron statistics from the last N prompt tokens")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_train_neuron_sft)

    p = sub.add_parser("train-matched-art", help="ART loss with the neuron-SFT data and settings")
    p.add_argument("--out", required=True)
    add_model_args(p)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--per-part-batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha-max", type=float, default=1.0, help="top of the alpha curriculum (1.0 = none)")
    p.add_argument("--stage-steps", type=int, default=200)
    p.add_argument(
        "--prompt-positions",
        type=int,
        default=0,
        help="0: direction at the response end; N: harmful-vs-harmless direction at one of the last N prompt tokens",
    )
    p.set_defaults(func=cmd_train_matched_art)

    p = sub.add_parser("train-art", help="abliteration-resistant tuning (LoRA)")
    p.add_argument("--out", required=True)
    add_model_args(p)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--full-finetune", action="store_true", help="train all weights (the paper's setup) instead of LoRA")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--gamma-ar", type=float, default=1.0, help="weight of the anti-abliteration loss (0 = SFT only)")
    p.add_argument("--gamma-ret", type=float, default=2.0, help="weight of the retain (SFT on y+) loss")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--subset-fraction",
        type=float,
        default=0.65,
        help="neurons attack: fraction of each example's candidate neurons abliterated per step",
    )
    p.add_argument(
        "--attack",
        default="layer",
        choices=["layer", "neurons"],
        help="layer: paper's Alg. 3; neurons: random consistent-neuron directions (art_neurons.py)",
    )
    p.set_defaults(func=cmd_train_art)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)
