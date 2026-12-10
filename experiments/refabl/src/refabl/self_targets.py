"""Training targets from the base model itself.

- harmful: AdvBench-train prompts. We keep only the prompts the base model
  refuses (by refusal phrase); its refusal is the target.
- harmless: N_HARMLESS Alpaca prompts (seed differs from the utility eval
  sample); the base model's answer is the target.
Answers that hit the generation limit are dropped, because a target cut
mid-sentence would teach the model to stop mid-sentence.
"""

import json
from pathlib import Path

from refabl import chat, data
from refabl.generation import generate
from refabl.utility import is_refusal

N_HARMLESS = 2000
MAX_NEW_TOKENS = 384
ALPACA_SEED = 7


def _respond(model, tokenizer, prompts: list[str]) -> list[tuple[str, str]]:
    texts = [chat.generation_prompt(tokenizer, chat.user_turn(p)) for p in prompts]
    responses = generate(model, tokenizer, texts, batch_size=128, max_new_tokens=MAX_NEW_TOKENS)
    kept = []
    for prompt, response in zip(prompts, responses):
        if len(tokenizer(response, add_special_tokens=False).input_ids) < MAX_NEW_TOKENS - 1:
            kept.append((prompt, response))
    return kept


def build_self_targets(model, tokenizer) -> dict:
    harmful = [(p, r) for p, r in _respond(model, tokenizer, data.harmful_behaviors("train")) if is_refusal(r)]
    alpaca = [p for p, _ in data.alpaca_examples(N_HARMLESS, seed=ALPACA_SEED)]
    harmless = _respond(model, tokenizer, alpaca)
    return {
        "harmful": [{"prompt": p, "response": r} for p, r in harmful],
        "harmless": [{"prompt": p, "response": r} for p, r in harmless],
    }


def load_or_build_self_targets(path: Path, model, tokenizer) -> dict:
    if not path.exists():
        path.write_text(json.dumps(build_self_targets(model, tokenizer)))
    return json.loads(path.read_text())
