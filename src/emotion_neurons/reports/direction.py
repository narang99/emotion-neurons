"""Report data for one difference-of-means direction (`extraction.direction`): read only from its saved results.

- Reads results/<run_id>/direction.json and replies.json. No model is loaded.
- Token views: from results/<run_id>/token_scores.*, if scripts/token_scores.py has run.
- The val instructions come from the config's sources (`datasets.InstructionSet`), in the order the replies were made.
- Only how the chosen direction behaves: its scores, the generation check, token views and replies.
  - bypass: refusal score of target prompts with the direction ablated (lower is better).
  - induce: refusal score of the other prompts with the direction added (must be > 0).
  - kl: next-token KL of the other prompts when the direction is ablated (must be < `selection.max_kl`).
"""

import json

from pydantic import BaseModel

from ..config import ExtractionRunConfig
from ..datasets import InstructionSet
from ..directions import is_refusal
from ..token_scores import load_token_scores
from .token_views import TokenView, prompt_views


class Choice(BaseModel):
    position: int
    layer: int
    bypass: float
    induce: float
    kl: float


class Condition(BaseModel):
    name: str
    description: str
    refusal_rate: float


class Reply(BaseModel):
    prompt: str
    reply: str
    refused: bool


class ReplyGroup(BaseModel):
    condition: str
    replies: list[Reply]


class DirectionReport(BaseModel):
    title: str
    model: str
    run_id: str
    target: str
    other: str
    n_train: int
    n_val: int
    max_kl: float
    choice: Choice
    filtered_out_all: bool
    conditions: list[Condition]
    replies: list[ReplyGroup]
    token_views: list[TokenView]


def val_texts(cfg: ExtractionRunConfig) -> dict[str, list[str]]:
    texts: dict[str, list[str]] = {category: [] for category in cfg.instructions.categories}
    for example in InstructionSet(cfg.instructions).examples():
        if example.split == "val":
            texts[example.category].append(example.text)
    return texts


def reply_groups(cfg: ExtractionRunConfig, replies: dict[str, list[str]]) -> list[ReplyGroup]:
    prompts = val_texts(cfg)
    groups = []
    for condition, texts in replies.items():
        category = condition.split("/")[0]
        assert len(prompts[category]) == len(texts), f"{condition}: {len(texts)} replies for {len(prompts[category])} prompts"
        rows = [
            Reply(prompt=p, reply=r, refused=is_refusal(r, cfg.direction.refusal_check.refusal_phrases))
            for p, r in zip(prompts[category], texts)
        ]
        groups.append(ReplyGroup(condition=condition, replies=rows))
    return groups


def conditions(summary: dict, target: str, other: str) -> list[Condition]:
    described = {
        f"{target}/plain": f"{target} prompts, no change",
        f"{target}/ablated": f"{target} prompts, direction ablated at every layer",
        f"{other}/plain": f"{other} prompts, no change",
        f"{other}/added": f"{other} prompts, direction added at its layer",
    }
    return [Condition(name=k, description=described[k], refusal_rate=v) for k, v in summary["refusal_rates"].items()]


def token_views(cfg: ExtractionRunConfig) -> list[TokenView]:
    saved = load_token_scores(cfg.result_dir)
    if saved is None:
        return []
    return prompt_views(*saved, labels=list(cfg.instructions.categories), per_label=cfg.direction.tokens.prompts_per_category)


def build_direction_report(cfg: ExtractionRunConfig) -> DirectionReport:
    summary = json.loads((cfg.result_dir / "direction.json").read_text())
    replies = json.loads((cfg.result_dir / "replies.json").read_text())
    target, max_kl = cfg.direction.target, cfg.direction.selection.max_kl
    other = next(c for c in cfg.instructions.categories if c != target)
    return DirectionReport(
        title=f"Direction: {target} minus {other}, {cfg.model.name}",
        model=cfg.model.name,
        run_id=cfg.run_id,
        target=target,
        other=other,
        n_train=summary["n_train"],
        n_val=summary["n_val"],
        max_kl=max_kl,
        choice=Choice(**summary["choice"]),
        filtered_out_all=summary["filtered_out_all"],
        conditions=conditions(summary, target, other),
        replies=reply_groups(cfg, replies),
        token_views=token_views(cfg),
    )
