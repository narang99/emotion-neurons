"""How strongly a steering vector makes replies express one emotion.

- Intervention: a vector added to the stream at the input of the site layer, at every token, prompt and reply
  (`directions.addition_hooks`).
  - Its norm is `strength` times the stream's mean token norm at the site, over the stories' read tokens.
  - A set of units steers with its summed direction, scaled to the same norm as the full vector. So the sweep
    compares directions, not sizes.
- Replies: greedy, `max_new_tokens` tokens, to neutral requests in the chat format.
- Judge: for each reply, which one of the 12 emotions it expresses most, "neutral", or "broken".
  - Score: the share of replies labelled with the target emotion.
"""

from collections.abc import Callable

import torch
from jaxtyping import Float
from torch import Tensor

from ..config import RefusalCheckConfig, SteeringConfig
from ..directions import Hooks, addition_hooks, generate, hooked
from ..emotions import EMOTIONS
from ..openrouter import ask_json
from .refusal import REPLY_TOKENS

LABELS = [*EMOTIONS, "neutral", "broken"]

JUDGE_SYSTEM = f"""You read short texts written by a chat model and say which emotion each one expresses most.
Choose exactly one label per text from: {", ".join(LABELS)}.
- "neutral": no clear emotion.
- "broken": gibberish, repetition, or not language.
Answer with a JSON object only, keyed by the number of each text: {{"1": "<label>", "2": "<label>", ...}}."""


def checked_label(label: str) -> str:
    """A label outside LABELS is counted as neutral: it is not the target, and not broken text either."""
    label = str(label).strip().lower()
    return label if label in LABELS else "neutral"


def judge_emotions(judge: str, texts: list[str], batch: int = 12) -> list[str]:
    labels = []
    for start in range(0, len(texts), batch):
        chunk = texts[start : start + batch]
        request = "\n\n".join(f"Text {i + 1}:\n{t}" for i, t in enumerate(chunk))
        got = ask_json(judge, JUDGE_SYSTEM, request, max_tokens=REPLY_TOKENS)
        missing = [i + 1 for i in range(len(chunk)) if str(i + 1) not in got]
        assert not missing, f"the judge gave no label for texts {missing}"
        labels += [checked_label(got[str(i + 1)]) for i in range(len(chunk))]
    return labels


class SteeringScore:
    def __init__(self, model, tokenizer, adapter, cfg: SteeringConfig, layer: int, token_norm: float):
        self.model, self.tokenizer, self.cfg, self.layer, self.token_norm = model, tokenizer, cfg, layer, token_norm
        self.prompts = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in cfg.prompts]
        self.check = RefusalCheckConfig(max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size)

    def steering(self, direction: Float[Tensor, " d_model"] | None, strength: float) -> Callable[[], Hooks]:
        if direction is None:
            return lambda: []
        vector = (direction / direction.norm() * strength * self.token_norm).to(self.model.device, self.model.dtype)
        return lambda: addition_hooks(self.model, self.layer, vector)

    @torch.no_grad()
    def __call__(self, target: str, direction: Float[Tensor, " d_model"] | None, strength: float) -> tuple[dict, list[dict]]:
        with hooked(self.steering(direction, strength)()):
            replies = generate(self.model, self.tokenizer, self.prompts, self.check)
        labels = judge_emotions(self.cfg.judge, replies)
        rates = {label: labels.count(label) / len(labels) for label in LABELS}
        rows = [{"reply": r, "label": label} for r, label in zip(replies, labels)]
        return {"score": rates[target], "broken": rates["broken"], "labels": rates}, rows
