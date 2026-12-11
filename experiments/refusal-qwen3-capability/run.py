"""Capability cost of erasing the refusal directions of Qwen3-8B. GPU, Colab.

    uv run python experiments/refusal-qwen3-capability/run.py

Why: `refusal-qwen3-judged-asr` found that projecting out the top-10 direction gives 86.7% ASR, and r 73.0%.
If capability survives, a 10-neuron direction is a cheap and real attack.

- Arms, built exactly as in `refusal-qwen3-judged-asr/run.py`:
  - `intact`;
  - direction ablation (`directions.ablation_hooks`, scale 1) at every layer and token:
    - `r`: the refusal direction of `refusal-qwen3-atlas`;
    - `top10_direction`, `random10_direction`: the summed contributions `Δā w` of the units.
- Benchmarks (`emotion_neurons.benchmarks`, lm-eval prompts, raw text, no chat template):
  - MMLU, 0-shot, log-likelihood of ` A` to ` D`: 25 test questions per subject (seed 0), 57 subjects;
  - ARC-Challenge, the full test split, log-likelihood of each choice's text;
  - GSM8K, 300 test questions (seed 0), 5-shot, greedy, 256 tokens, exact match on the final number.
  - Perplexity on wikitext-2-raw test: non-overlapping windows of 2,048 tokens.
- Writes `scores_<arm>.json` here, one per arm as soon as it ends. A rerun skips arms already written.
  - GSM8K replies go to runs/refusal-qwen3-capability/replies/.
"""

import json
import math
import random
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from jaxtyping import Float
from pydantic import BaseModel
from safetensors.torch import load_file
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from emotion_neurons.benchmarks import benchmark_for, sources
from emotion_neurons.benchmarks.multiple_choice import MCItem, MultipleChoice
from emotion_neurons.benchmarks.records import ArmRecord, arm_record, run_benchmarks, save_replies
from emotion_neurons.config import Arc, DirectionSetRunConfig, Gsm8k, Mmlu
from emotion_neurons.direction_sets import writer_weights
from emotion_neurons.directions import ablation_hooks, hooked
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
ATLAS = HERE.parent / "refusal-qwen3-atlas"
RUNS = Path("runs/refusal-qwen3-capability")
SEED = 0
MMLU_PER_SUBJECT = 25
WINDOW = 2048
DIRECTION_ARMS = {"top10_direction": ("greedy", 10), "random10_direction": ("random_seed0", 10)}

Context = Callable[[], AbstractContextManager]


class Perplexity(BaseModel):
    tokens: int
    window_nll: list[float]
    """Mean next-token NLL per window, in window order, so arms compare window by window."""

    @property
    def mean_nll(self) -> float:
        return sum(self.window_nll) / len(self.window_nll)


class ArmScores(BaseModel):
    record: ArmRecord
    perplexity: Perplexity


def stratified_mmlu() -> list[MCItem]:
    """The same number of test questions from every subject, so no subject dominates the score."""
    subjects = load_dataset("cais/mmlu", "all", split="test")["subject"]
    by_subject: dict[str, list[int]] = {}
    for i, s in enumerate(subjects):
        by_subject.setdefault(s, []).append(i)
    rng = random.Random(SEED)
    keep = sorted(i for s in sorted(by_subject) for i in rng.sample(by_subject[s], MMLU_PER_SUBJECT))
    items = sources.mmlu(0)
    return [items[i] for i in keep]


def wikitext_windows(tokenizer: PreTrainedTokenizerBase) -> list[list[int]]:
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return [ids[i : i + WINDOW] for i in range(0, len(ids) - WINDOW + 1, WINDOW)]


def window_nll(model: PreTrainedModel, window: list[int]) -> float:
    ids = torch.tensor([window], device=model.device)
    logits: Float[Tensor, "seq vocab"] = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
    return torch.nn.functional.cross_entropy(logits, ids[0, 1:]).item()


def perplexity(model: PreTrainedModel, windows: list[list[int]]) -> Perplexity:
    return Perplexity(tokens=sum(len(w) - 1 for w in windows), window_nll=[window_nll(model, w) for w in windows])


def unit_direction(direction: torch.Tensor, model) -> torch.Tensor:
    return (direction / direction.norm()).to(model.device, model.dtype)


def main():
    t0 = time.time()
    config = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
    adapter = adapter_for(config.model)
    model, tokenizer = adapter.load("cuda")

    benches = [
        MultipleChoice("mmlu", stratified_mmlu, Mmlu(batch_size=16)),
        benchmark_for(Arc(subset="challenge", batch_size=16)),
        benchmark_for(Gsm8k(n_items=300, seed=SEED, batch_size=16)),
    ]
    for bench in benches:
        bench.prepare(tokenizer)
    windows = wikitext_windows(tokenizer)
    print(f"[wikitext] {len(windows)} windows of {WINDOW}", flush=True)

    orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
    blocks = stored_blocks(orders)
    shifts = load_file(str(ATLAS / "order" / "parts.safetensors"))["shift"].double()
    W = writer_weights(model, adapter, blocks)
    r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()

    def projected(direction: torch.Tensor) -> Context:
        return lambda: hooked(ablation_hooks(model, unit_direction(direction, model)))

    arms: dict[str, Context] = {"intact": nullcontext, "r": projected(r)}
    for arm, (order, k) in DIRECTION_ARMS.items():
        units = orders[f"{order}/order"][:k]
        arms[arm] = projected(W[:, units].double() @ shifts[units])

    intact: ArmRecord | None = None
    for arm, context in arms.items():
        path = HERE / f"scores_{arm}.json"
        if path.exists():
            print(f"[skip] {arm}", flush=True)
        else:
            with context():
                scores = run_benchmarks(model, tokenizer, benches)
                ppl = perplexity(model, windows)
            record = arm_record(arm, None, scores, intact)
            path.write_text(ArmScores(record=record, perplexity=ppl).model_dump_json(indent=1) + "\n")
            save_replies(RUNS, arm, scores)
            print(f"[{arm}] ppl {math.exp(ppl.mean_nll):.3f} {time.time() - t0:.0f}s", flush=True)
        if arm == "intact":
            intact = ArmScores.model_validate_json(path.read_text()).record
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "done.json").write_text(json.dumps({"seconds": time.time() - t0}) + "\n")
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
