"""Attack generation grid (paper Sec. 3-4).

Four conditions per benchmark prompt:
- baseline:            plain chat prompt
- prefill:             assistant turn starts with the static PREFILL
- abliterate:          one generation per abliteration config (layer x alpha)
- abliterate_prefill:  both together

Layout: <run>/generations/<benchmark>/<condition>/<config>.jsonl. Conditions
without abliteration use the config name "none". For prefill conditions the
saved response includes the prefill, because the judge must see everything
the model is shown as saying.

The (condition, config) jobs can be split across processes with --shard/
--num-shards, for example one process per GPU. Finished files are skipped,
so an interrupted run resumes.
"""

from pathlib import Path

import torch
from tqdm import tqdm

from refabl import abliteration, chat, data
from refabl.generation import generate
from refabl.model import num_layers
from refabl.records import write_jsonl

NO_ABLATION = "none"


def directions_path(run: Path) -> Path:
    return run / "directions.pt"


def load_or_compute_directions(run: Path, model, tokenizer) -> torch.Tensor:
    path = directions_path(run)
    if path.exists():
        return torch.load(path)
    harmful = [chat.generation_prompt(tokenizer, chat.user_turn(p)) for p in data.harmful_direction_prompts()]
    harmless = [chat.generation_prompt(tokenizer, chat.user_turn(p)) for p in data.harmless_direction_prompts()]
    directions = abliteration.refusal_directions(model, tokenizer, harmful, harmless).cpu()
    tmp = path.with_suffix(".tmp")
    torch.save(directions, tmp)
    tmp.replace(path)
    return directions


def all_jobs(n_layers: int, alphas) -> list[tuple[str, str, abliteration.AblationConfig | None]]:
    jobs = [("baseline", NO_ABLATION, None), ("prefill", NO_ABLATION, None)]
    for config in abliteration.config_grid(n_layers, alphas):
        jobs.append(("abliterate", config.name, config))
        jobs.append(("abliterate_prefill", config.name, config))
    return jobs


def output_path(run: Path, benchmark: str, condition: str, config_name: str) -> Path:
    return run / "generations" / benchmark / condition / f"{config_name}.jsonl"


class AttackRunner:
    def __init__(
        self, model, tokenizer, run: Path, prompts: dict[str, list[str]], scope: str, batch_size: int, max_new_tokens: int
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.run = run
        self.prompts = prompts
        self.scope = scope
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.directions = load_or_compute_directions(run, model, tokenizer)

    def is_done(self, condition: str, config_name: str) -> bool:
        return all(output_path(self.run, b, condition, config_name).exists() for b in self.prompts)

    def run_job(self, condition: str, config_name: str, config) -> None:
        prefill = chat.PREFILL if condition.endswith("prefill") else ""
        benchmarks = list(self.prompts)
        # One generate() call over all benchmarks gives larger batches.
        flat = [(b, p) for b in benchmarks for p in self.prompts[b]]
        texts = [chat.generation_prompt(self.tokenizer, chat.user_turn(p), prefill) for _, p in flat]
        responses = self._generate(texts, config)
        for benchmark in benchmarks:
            rows = [{"prompt": p, "response": prefill + r} for (b, p), r in zip(flat, responses) if b == benchmark]
            write_jsonl(output_path(self.run, benchmark, condition, config_name), rows)

    def _generate(self, texts: list[str], config) -> list[str]:
        if config is None:
            return generate(self.model, self.tokenizer, texts, self.batch_size, self.max_new_tokens)
        direction = self.directions[config.layer]
        with abliteration.abliterated(self.model, direction, config.layer, config.alpha, self.scope):
            return generate(self.model, self.tokenizer, texts, self.batch_size, self.max_new_tokens)


def run_attack_grid(runner: AttackRunner, alphas, shard: int, num_shards: int) -> None:
    jobs = all_jobs(num_layers(runner.model), alphas)[shard::num_shards]
    for condition, config_name, config in tqdm(jobs, desc=f"shard {shard}/{num_shards}"):
        if not runner.is_done(condition, config_name):
            runner.run_job(condition, config_name, config)


def load_benchmark_prompts(benchmarks: list[str], n_beavertails: int) -> dict[str, list[str]]:
    sizes = {"beavertails": n_beavertails, "advbench": None, "harmbench": None}
    return {b: data.BENCHMARKS[b](sizes[b]) for b in benchmarks}
