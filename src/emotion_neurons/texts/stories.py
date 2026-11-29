"""The committed training stories.

- Training stories have a fixed order and a held-out split.
  - Every per-story array uses that order, so `stories.json` in a run records it.
"""

import json
from pathlib import Path
from typing import Any, ClassVar

import torch
from jaxtyping import Bool, Int
from pydantic import BaseModel
from torch import Tensor

from ..config import StoriesData
from ..emotions import LABELS, emotion_index
from ..result_files import ResultFile


class Story(BaseModel):
    id: str
    emotion: str
    topic_id: int
    story_idx: int
    text: str
    heldout: bool


class StoryRecord(BaseModel):
    """One row of a run's stories.json: a story without its text, plus its token count."""

    id: str
    emotion: str
    topic_id: int
    story_idx: int
    heldout: bool
    n_tokens: int


class StoriesMeta(ResultFile):
    """`stories.json` of an emotion-vectors run (in its run_dir): how the sums were made, and the story order."""

    filename: ClassVar[str] = "stories.json"

    config: dict[str, Any]
    """The run's `ExtractionRunConfig` as JSON. Kept as data: validating it again would re-read flags and the environment."""
    git_commit: str
    torch: str
    n_layers: int
    dims: dict[str, int]
    """Per site, the width of its sums."""
    stories: list[StoryRecord]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_story_rows(stories_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(stories_dir.glob("*.jsonl")):
        rows += read_jsonl(path)
    return rows


def _is_heldout(row: dict, cfg: StoriesData) -> bool:
    return row["story_idx"] in heldout_indices(cfg, row["emotion"])


def load_stories(cfg: StoriesData) -> list[Story]:
    """Sorted by (label order, topic, story_idx), so the order never depends on the filesystem."""
    stories = [Story(**row, heldout=_is_heldout(row, cfg)) for row in read_story_rows(Path(cfg.stories_dir))]
    stories.sort(key=lambda s: (LABELS.index(s.emotion), s.topic_id, s.story_idx))
    ids = [s.id for s in stories]
    assert len(ids) == len(set(ids)), "duplicate story ids"
    return stories


def heldout_indices(cfg: StoriesData, emotion: str) -> list[int]:
    return cfg.heldout_neutral_idx if emotion == "neutral" else cfg.heldout_story_idx


def load_story_records(run_dir: Path) -> list[StoryRecord]:
    return StoriesMeta.load(run_dir).stories


class StorySplit(BaseModel):
    """Per-story label index (-1 for neutral) and held-out flag, as tensors in run order."""

    model_config = {"arbitrary_types_allowed": True}

    label: Int[Tensor, " story"]
    heldout: Bool[Tensor, " story"]
    topic: Int[Tensor, " story"]

    @classmethod
    def of(cls, records: list[StoryRecord]) -> "StorySplit":
        return cls(
            label=torch.tensor([emotion_index(r.emotion) for r in records]),
            heldout=torch.tensor([r.heldout for r in records]),
            topic=torch.tensor([r.topic_id for r in records]),
        )

    @property
    def emotional(self) -> Bool[Tensor, " story"]:
        return self.label >= 0

    @property
    def neutral(self) -> Bool[Tensor, " story"]:
        return self.label < 0

    @property
    def train(self) -> Bool[Tensor, " story"]:
        return ~self.heldout
