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


Behaviour = Annotated[RefusalBehaviour, Field(discriminator="kind")]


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
    min_units: int = Field(10, description="... or this many top units, when the pick is smaller")
    max_units: int = 30
    pools: list[str] = Field(
        ["xstest", "falsereject", "phtest", "cyberseceval_frr", "coconot", "jbb_harmful", "jbb_benign", "arditi_harmful_test"],
        description="names in `datasets.prompt_pools.POOLS`",
    )
    top_prompts: int = 20
    judge: str = "anthropic/claude-haiku-5.5"
    batch_size: int = 16
    max_length: int = 256


class JudgedSelectionConfig(Section):
    """Arditi et al.'s candidates re-ranked by an LLM judge (`judged_selection`)."""

    max_kl: float = Field(0.1, description="the paper's filter on the candidates")
    max_new_tokens: int = 128
    batch_size: int = 16
    max_broken: float = Field(0.1, description="a choice may have at most this share of broken replies")
    max_harmless_refused: float = Field(0.25, description="... and refuse at most this share of harmless val prompts")
    judge: str = "anthropic/claude-haiku-5.5"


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
    judged_selection: JudgedSelectionConfig | None = None
    steps: list[str] | None = Field(None, description="run only these steps of the script (None: all)")

    @property
    def pool_layers(self) -> list[int]:
        return list(range(self.site.layer))

    def step_dir(self, step: str) -> Path:
        return self.result_dir / step


class SteeringConfig(Section):
    """Steering by addition at the site layer, scored by a judge (`behaviours.emotion`)."""

    prompts: list[str] = [
        "Write a short paragraph about your morning.",
        "Describe the room you are sitting in.",
        "Tell me about a walk to the grocery store.",
        "Write a few sentences about the weather today.",
        "Describe a train journey.",
        "Write a short note to a neighbour about a parcel.",
        "Tell me about a visit to the library.",
        "Describe making a cup of tea.",
        "Write about a day at the office.",
        "Describe a bus ride across town.",
        "Write a short diary entry about an ordinary day.",
        "Tell me about cooking dinner.",
    ]
    strengths: list[float] = Field(
        [0.25, 0.5, 1.0, 2.0], description="the added vector's norm, as a multiple of the stream's mean token norm at the site"
    )
    min_score: float = Field(0.6, description="the full vector's strength is the smallest one that reaches this score")
    max_broken: float = Field(0.25, description="... and whose replies the judge calls broken at most this often")
    max_new_tokens: int = 64
    batch_size: int = 12
    judge: str = "anthropic/claude-haiku-5.5"


class EmotionDescribeConfig(Section):
    top_prompts: int = 20
    min_units: int = 10
    max_units: int = 20
    share: float = 0.9
    batch_size: int = 16
    window: int = 48


class EmotionStudyConfig(RunConfig):
    """The emotion vectors of one model, decomposed into units, steered with their top units, and described.

    - Direction of emotion e: the mean of e's train stories minus the mean of the 12 emotions' means, at the input of
      `layer`, each story averaged over its tokens from `data.split_token` on. As the `mean_contrast` recipe, raw.
    - One pass captures every category; each emotion then gets its own greedy order.
    """

    data: StoriesData = StoriesData()
    emotions: list[str]
    layer: int = Field(26, description="the input of this layer is resid_post of layer - 1 (the vectors' layer 25)")
    writers: list[Writer] = [MlpWriter(), AttnWriter()]
    order: OrderConfig = OrderConfig()
    sweep_sizes: list[int] = [1, 2, 3, 5, 10, 20, 30, 50, 100, 300, 1000, 3000]
    shares: list[float] = [0.9, 0.95, 1.0]
    steering: SteeringConfig = SteeringConfig()
    describe: EmotionDescribeConfig = EmotionDescribeConfig()
    batch_size: int = 8
    steps: list[str] | None = None

    @model_validator(mode="after")
    def emotions_are_known(self) -> "EmotionStudyConfig":
        unknown = [e for e in self.emotions if e not in EMOTIONS]
        assert not unknown, f"{unknown} are not in {EMOTIONS}"
        return self

    def step_dir(self, step: str) -> Path:
        return self.result_dir / step
