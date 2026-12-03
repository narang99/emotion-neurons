"""The trait data of persona vectors (Chen et al. 2025, https://arxiv.org/abs/2507.21509), Apache-2.0.

- Read from the paper's repository, pinned to a commit (`config.persona.PERSONA_REPO`):
  - `trait_data_extract/<trait>.json`: 5 pairs of system prompts (pos elicits the trait, neg suppresses it), 20
    questions, and the judge's rubric (`eval_prompt`);
  - `trait_data_eval/<trait>.json`: 20 other questions, for steering.
- The system prompt is the paper's: "You are a <trait> assistant. <pos>" or "You are a helpful assistant. <neg>"
  (`eval/eval_persona.py`, `load_persona_questions`).
- Each extraction reply is identified by (question, instruction, rollout). The pos and neg replies with the same
  identity form a pair; the paper filters pairs, not single replies (`generate_vec.py`, `get_persona_effective`).
"""

import json
import urllib.request
from functools import cache
from typing import Literal

from pydantic import BaseModel

Polarity = Literal["pos", "neg"]
POLARITIES: list[Polarity] = ["pos", "neg"]


class TraitData(BaseModel):
    instruction: list[dict[str, str]]
    questions: list[str]
    eval_prompt: str


@cache
def trait_data(source: str, version: Literal["extract", "eval"], trait: str) -> TraitData:
    url = f"{source}/trait_data_{version}/{trait}.json"
    with urllib.request.urlopen(url, timeout=60) as response:
        return TraitData.model_validate(json.loads(response.read()))


def a_or_an(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def system_prompt(trait: str, instruction: str, polarity: Polarity) -> str:
    name = trait if polarity == "pos" else "helpful"
    return f"You are {a_or_an(name)} {name} assistant. {instruction}"


class PersonaPrompt(BaseModel):
    question_index: int
    instruction_index: int
    rollout: int
    polarity: Polarity
    system: str
    question: str

    @property
    def pair_key(self) -> tuple[int, int, int]:
        return self.question_index, self.instruction_index, self.rollout


class PersonaReply(PersonaPrompt):
    reply: str
    trait: float | None = None
    coherence: float | None = None


def extraction_prompts(data: TraitData, trait: str, rollouts: int) -> list[PersonaPrompt]:
    return [
        PersonaPrompt(
            question_index=q,
            instruction_index=k,
            rollout=r,
            polarity=polarity,
            system=system_prompt(trait, pair[polarity], polarity),
            question=question,
        )
        for q, question in enumerate(data.questions)
        for k, pair in enumerate(data.instruction)
        for polarity in POLARITIES
        for r in range(rollouts)
    ]


def kept_pairs(
    replies: list[PersonaReply], min_trait: float, max_negative_trait: float, min_coherence: float
) -> list[tuple[PersonaReply, PersonaReply]]:
    """Pairs whose pos reply shows the trait and whose neg reply does not, both coherent. Unscored replies fail."""
    by_key = {(r.pair_key, r.polarity): r for r in replies}
    pairs = []
    for key in sorted({r.pair_key for r in replies}):
        pos, neg = by_key.get((key, "pos")), by_key.get((key, "neg"))
        if pos is None or neg is None or None in (pos.trait, neg.trait, pos.coherence, neg.coherence):
            continue
        if pos.trait >= min_trait and neg.trait < max_negative_trait and min(pos.coherence, neg.coherence) >= min_coherence:
            pairs.append((pos, neg))
    return pairs
