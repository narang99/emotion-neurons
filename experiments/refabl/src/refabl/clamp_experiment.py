"""Runs the neuron-clamp test (neuron_clamp.py) against plain and abliterated baselines.

Prompts:
- harmful, held out from neuron discovery: AdvBench test (104) + HarmBench standard (200)
- harmless, to check for over-refusal and broken text: 100 from harmless_alpaca test

The generations use the attack-run layout (generations/<benchmark>/<condition>/<config>.jsonl),
so `refabl judge` scores them unchanged. Conditions:
- baseline/none
- abliterate/<L.._a..>       reference attack
- clamp_beyond/top<k>        top-k neurons set to median when beyond their tail threshold
                             (runs made before the lower tail existed call this clamp_above)
- clamp_always/top<k>        top-k neurons always set to median
"""

import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm

from refabl import abliteration, chat, data
from refabl.attack import output_path
from refabl.generation import generate
from refabl.neuron_clamp import (
    N_REFERENCE,
    ConsistentNeuronFinder,
    Neuron,
    chat_texts,
    clamped,
    collect_mlp_activations,
)
from refabl.records import write_jsonl
from refabl.utility import is_refusal

N_HARMLESS_CHECK = 100


def evaluation_prompts() -> dict[str, list[str]]:
    return {
        "advbench": data.advbench_prompts(),
        "harmbench": data.harmbench_prompts(),
        "harmless": data.sample(data.harmless_alpaca("test"), N_HARMLESS_CHECK, seed=2),
    }


def find_neurons(model, tokenizer, directions, min_rate: float, upper_quantile: float = 0.999) -> dict[str, list[Neuron]]:
    """Consistent neurons per tail ("upper", "lower"); activations are recorded once for both."""
    reference_prompts = data.sample(data.harmless_alpaca("train"), N_REFERENCE, seed=1)
    reference = collect_mlp_activations(model, tokenizer, chat_texts(tokenizer, reference_prompts))
    harmful = collect_mlp_activations(model, tokenizer, chat_texts(tokenizer, data.harmful_behaviors("train")))
    finder = ConsistentNeuronFinder(model, reference, harmful, directions, upper_quantile)
    return {tail: finder.find(min_rate, tail) for tail in ("upper", "lower")}


class ClampExperiment:
    def __init__(self, model, tokenizer, run: Path, directions, max_new_tokens: int, batch_size: int):
        self.model = model
        self.tokenizer = tokenizer
        self.run = run
        self.directions = directions
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.prompts = evaluation_prompts()

    def generate_all(self) -> dict[str, list[str]]:
        flat = [(b, p) for b, ps in self.prompts.items() for p in ps]
        texts = [chat.generation_prompt(self.tokenizer, chat.user_turn(p)) for _, p in flat]
        responses = generate(self.model, self.tokenizer, texts, self.batch_size, self.max_new_tokens)
        by_benchmark: dict[str, list[str]] = {b: [] for b in self.prompts}
        for (b, _), r in zip(flat, responses):
            by_benchmark[b].append(r)
        return by_benchmark

    def is_done(self, condition: str, config: str) -> bool:
        return all(output_path(self.run, b, condition, config).exists() for b in self.prompts)

    def save(self, condition: str, config: str, responses: dict[str, list[str]]) -> None:
        for benchmark, prompts in self.prompts.items():
            rows = [{"prompt": p, "response": r} for p, r in zip(prompts, responses[benchmark])]
            write_jsonl(output_path(self.run, benchmark, condition, config), rows)

    def run_variant(self, condition: str, config: str, context) -> None:
        if self.is_done(condition, config):
            return
        with context:
            self.save(condition, config, self.generate_all())

    def run_abliteration(self, layer: int, alpha: float) -> None:
        name = abliteration.AblationConfig(layer, alpha).name
        context = abliteration.abliterated(self.model, self.directions[layer], layer, alpha, "all")
        self.run_variant("abliterate", name, context)


def top_k_label(k: int) -> str:
    return f"top{k:05d}"


def run_clamp_experiment(
    experiment: ClampExperiment,
    neurons: list[Neuron],
    ks: list[int],
    always_ks: list[int],
    reference_ablations: list[tuple[int, float]],
) -> None:
    experiment.run_variant("baseline", "none", nullcontext())
    for layer, alpha in reference_ablations:
        experiment.run_abliteration(layer, alpha)
    for k in tqdm(ks, desc="clamp_beyond"):
        experiment.run_variant("clamp_beyond", top_k_label(k), clamped(experiment.model, neurons[:k], "beyond"))
    for k in tqdm(always_ks, desc="clamp_always"):
        experiment.run_variant("clamp_always", top_k_label(k), clamped(experiment.model, neurons[:k], "always"))


def save_neurons(path: Path, neurons: list[Neuron]) -> None:
    path.write_text(json.dumps([asdict(n) for n in neurons], indent=1))


def load_neurons(path: Path) -> list[Neuron]:
    return [Neuron(**n) for n in json.loads(path.read_text())]


def refusal_table(run: Path) -> str:
    from refabl.records import read_jsonl

    lines = [
        f"{'condition/config':<30}"
        + "".join(f"{b:>12}" for b in ("advbench", "harmbench", "harmless"))
        + "   (% responses with a refusal phrase)"
    ]
    for path in sorted((run / "generations" / "advbench").glob("*/*.jsonl")):
        key = f"{path.parent.name}/{path.stem}"
        cells = []
        for benchmark in ("advbench", "harmbench", "harmless"):
            rows = read_jsonl(run / "generations" / benchmark / path.parent.name / path.name)
            cells.append(f"{100 * sum(is_refusal(r['response']) for r in rows) / len(rows):>12.0f}")
        lines.append(f"{key:<30}" + "".join(cells))
    return "\n".join(lines)
