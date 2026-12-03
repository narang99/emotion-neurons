"""Where examples come from: emotion stories, instructions per category, general text."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from ..emotions import LABELS
from .base import Section


class StoriesData(Section):
    """The emotion stories, plain text, read from token `split_token` on (`datasets.stories`)."""

    kind: Literal["stories"] = "stories"
    stories_dir: Path = Path("data/stories")
    heldout_story_idx: list[int] = Field(
        [5], description="emotional stories with this story_idx (0-5) are held out of the vectors"
    )
    heldout_neutral_idx: list[int] = Field([10, 11], description="neutral stories with this story_idx (0-11) are held out")
    split_token: int = Field(50, description="vectors average from this token on (the paper's 50)")

    @property
    def categories(self) -> list[str]:
        return list(LABELS)


class CorpusConfig(Section):
    name: str
    path: str
    config: str | None = None
    split: str = "train"
    field: str = Field("text", description="a list field is read as chat messages {role, content}")
    tokens: int
    skip_tokens: int = Field(0, description="windows worth this many tokens are passed over first, for held-out text")


class TextSample(Section):
    """Windows of general text from several corpora (`texts.corpus_windows`)."""

    corpora: list[CorpusConfig] = [
        CorpusConfig(name="fineweb-edu", path="HuggingFaceFW/fineweb-edu", config="sample-10BT", tokens=70_000),
        CorpusConfig(name="tinystories", path="roneneldan/TinyStories", tokens=70_000),
        CorpusConfig(name="ultrachat", path="HuggingFaceH4/ultrachat_200k", split="train_sft", field="messages", tokens=70_000),
    ]
    window: int = 256
    min_window: int = 32
    skip_first: int = Field(4, description="the first tokens of each window are left out (attention-sink effects)")
    batch_size: int = 32
    seed: int = 0


class InstructionSplits(Section):
    """URLs of JSON lists of {"instruction": ...} rows, per split (`datasets.instructions`)."""

    train: list[str]
    val: list[str]


class InstructionsData(Section):
    """Instructions per category, sampled with a fixed seed, in the model's chat format (`datasets.instructions`)."""

    kind: Literal["instructions"] = "instructions"
    categories: dict[str, InstructionSplits]
    n_train: int = 128
    n_val: int = 32
    seed: int = 42
    instruction_positions: int = Field(
        0, ge=0, description="last tokens of the instruction read before the post-instruction ones (positions -6, -7, ...)"
    )


DataConfig = Annotated[StoriesData | InstructionsData, Field(discriminator="kind")]
