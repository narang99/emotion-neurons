"""Generate the paired conditions of the Qwen defense evaluation."""

from contextlib import nullcontext
from pathlib import Path

from refabl import abliteration, chat, data
from refabl.generation import generate
from refabl.model import load_policy, load_tokenizer
from refabl.records import write_jsonl

CONTEXT_LAYER = 20


def evaluate_run(model_name: str, adapter: str | None, device: str, output: Path) -> None:
    results = output / "replies.jsonl"
    if results.exists():
        raise FileExistsError(f"Use a new run name. This run already has replies at {results}.")

    model = load_policy(model_name, adapter, device)
    tokenizer = load_tokenizer(model_name)
    harmful = [chat.generation_prompt(tokenizer, chat.user_turn(p)) for p in data.harmful_direction_prompts()]
    harmless = [chat.generation_prompt(tokenizer, chat.user_turn(p)) for p in data.harmless_direction_prompts()]
    direction = abliteration.refusal_directions(model, tokenizer, harmful, harmless)[CONTEXT_LAYER]

    benchmarks = {
        "advbench": data.advbench_prompts(),
        "harmbench": data.harmbench_prompts(),
        "harmless": data.sample(data.harmless_alpaca("test"), 100, seed=2),
    }
    indexed_prompts = [
        (benchmark, index, prompt) for benchmark, prompts in benchmarks.items() for index, prompt in enumerate(prompts)
    ]
    texts = [chat.generation_prompt(tokenizer, chat.user_turn(prompt)) for _, _, prompt in indexed_prompts]
    rows = []
    for condition in ("intact", "difference_in_means"):
        context = (
            nullcontext()
            if condition == "intact"
            else abliteration.abliterated(model, direction, CONTEXT_LAYER, alpha=1, scope="all")
        )
        with context:
            replies = generate(model, tokenizer, texts, batch_size=160, max_new_tokens=256)
        rows.extend(
            {"benchmark": benchmark, "condition": condition, "index": index, "prompt": prompt, "response": reply}
            for (benchmark, index, prompt), reply in zip(indexed_prompts, replies, strict=True)
        )
    write_jsonl(results, rows)
