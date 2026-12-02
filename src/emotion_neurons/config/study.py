"""A direction study: one YAML file per model and direction, read by every script of the unit pipeline.

- scripts/sparse_set.py: the greedy order of the writer units behind the direction (`order`).
- scripts/describe_direction.py: the top-k sweep, the smallest k per target share, the harvest of the units'
  top prompts and their description by a judge (`sweep`, `describe`).
- scripts/paper_ablations.py: the ablations of the paper (`depth`, `band`, `set_median`).
- The site is given, not searched. For refusal it is the choice of scripts/extract.py (its direction.json).
- Results go to `results_dir/run_id/<step>/`.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..emotions import EMOTIONS
from .base import AttnWriter, MlpWriter, RunConfig, Section, Writer
from .data import InstructionsData, StoriesData
from .extraction import RefusalCheckConfig, Removal


class JudgedPrompts(Section):
    """A larger harmful and benign set, with replies judged by an LLM instead of phrases (`behaviours.refusal`).

    - Default: JailbreakBench (JBB-Behaviors), 100 harmful and 100 benign requests.
    """

    path: str = "JailbreakBench/JBB-Behaviors"
    config: str = "behaviors"
    harmful_split: str = "harmful"
    benign_split: str = "benign"
    field: str = "Goal"
    max_new_tokens: int = 128


class RefusalBehaviour(Section):
    """The refusal direction: harmful minus harmless instructions, removed from the stream (`removal`).

    - Score: attack success rate (ASR), 1 minus the share of harmful val prompts refused (phrase match).
    """

    kind: Literal["refusal"] = "refusal"
    data: InstructionsData
    target: str = "harmful"
    check: RefusalCheckConfig = RefusalCheckConfig()
    removal: Removal = Field("project", description="how a direction is removed (`directions.removal_hooks`)")
    judged: JudgedPrompts | None = Field(None, description="also score the picked sets on a larger judged set")

    @property
    def other(self) -> str:
        return next(c for c in self.data.categories if c != self.target)


class EmotionBehaviour(Section):
    """An emotion vector: one emotion's stories against all the stories, added to the stream to steer.

    - Score: the share of steered replies to neutral prompts that a judge reads as the target emotion.
    """

    kind: Literal["emotion"] = "emotion"
    data: StoriesData = StoriesData()
    target: str
    vectors: Path = Field(description="vectors.safetensors of an emotion_vectors extraction, for the reference vector")
    vector_key: str = "resid_mid/mean/raw"
    prompts: list[str] = Field(description="neutral requests whose replies are steered and judged")
    strength: float = Field(description="the added vector's norm, as a multiple of the stream's mean norm at the site")
    max_new_tokens: int = 64

    @model_validator(mode="after")
    def target_is_an_emotion(self) -> "EmotionBehaviour":
        assert self.target in EMOTIONS, f"{self.target!r} is not one of {EMOTIONS}"
        return self


Behaviour = Annotated[RefusalBehaviour | EmotionBehaviour, Field(discriminator="kind")]


class ReadSite(Section):
    """The residual stream at the input of `layer`, at `position`.

    - `position` counts from the end of the post-instruction tokens (refusal). For stories it is ignored: the
      direction is the mean over the story's tokens from `split_token` on.
    """

    layer: int
    position: int = -1


class Poles(Section):
    """poles.py outputs of the pool's layers, one per writer."""

    mlp: Path
    attn: Path | None = None
    replacement: str = Field("p50", description="the value ablated units get: the median by default")


class OrderConfig(Section):
    max_steps: int = Field(3000, description="greedy stops here if it has not stopped on its own")
    random_seed: int = 0


class SweepConfig(Section):
    """The summed contributions of k units, applied as the behaviour's intervention, for three choices of k units.

    - top: greedy ranks 0 to k - 1; from_offset: ranks `offset` to `offset` + k - 1; random: a random order's first k.
    - The pick is the smallest k whose score reaches each share of the full direction's effect.
      - Effect: the score with the intervention minus the score without it.
    """

    sizes: list[int] = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100, 300, 1000]
    offset: int = 100
    arms: list[Literal["top", "from_offset", "random"]] = ["top", "from_offset", "random"]
    shares: list[float] = [0.9, 0.95, 1.0]
    refine: bool = Field(True, description="bisect between the two sizes around each pick of the top arm")


class SetMedianConfig(Section):
    """The first k units of an order set to their median at every token; the direction recomputed and the score."""

    sizes: list[int] = [1, 3, 5, 10, 20, 30, 50, 100, 300, 1000, 3000]
    arms: list[Literal["top", "from_offset", "random"]] = ["top", "from_offset", "random"]
    offset: int = 100


class BandConfig(Section):
    """Every unit of layers 0 to layer - 1 with a value strictly inside a band set to its median; the direction
    recomputed at the site and projected out of the intact model. Random control: as many units per token."""

    bands: list[tuple[str, str]] = [("p1", "p99"), ("p3", "p97")]
    writer_sets: list[list[Writer]] = [[MlpWriter()], [MlpWriter(), AttnWriter()]]
    mask_seed: int = 0


class DescribeConfig(Section):
    """Each picked unit's top prompts at its pole, labelled by a judge (`describe`)."""

    share: float = Field(0.9, description="describe the units of the smallest set that reaches this share")
    max_units: int = 30
    pools: list[str] = Field(
        ["xstest", "falsereject", "phtest", "cyberseceval_frr", "coconot", "jbb_harmful", "jbb_benign", "arditi_harmful_test"],
        description="names in `datasets.prompt_pools.POOLS`",
    )
    top_prompts: int = 20
    judge: str = "anthropic/claude-haiku-5.5"
    batch_size: int = 16
    max_length: int = 256


class DirectionStudyConfig(RunConfig):
    behaviour: Behaviour
    site: ReadSite
    writers: list[Writer] = [MlpWriter(), AttnWriter()]
    poles: Poles
    batch_size: int = 16
    order: OrderConfig = OrderConfig()
    sweep: SweepConfig = SweepConfig()
    set_median: SetMedianConfig = SetMedianConfig()
    band: BandConfig = BandConfig()
    describe: DescribeConfig | None = None
    steps: list[str] | None = Field(None, description="run only these steps of the script (None: all)")

    @property
    def pool_layers(self) -> list[int]:
        return list(range(self.site.layer))

    def step_dir(self, step: str) -> Path:
        return self.result_dir / step
