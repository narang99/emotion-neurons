"""A persona-vector study (Chen et al. 2025): one trait of one model, decomposed into units (scripts/persona_study.py).

- The trait data (system prompts, questions, the judge's rubric) come from the paper's repository, pinned to a commit.
- Defaults follow the paper, except where a field says otherwise.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field

from .base import AttnWriter, MlpWriter, RunConfig, Section, Writer
from .study import BandConfig, OrderConfig, Poles, SetMedianConfig

PERSONA_REPO = (
    "https://raw.githubusercontent.com/safety-research/persona_vectors/b8e0f044fe2410a6fad579f38324f03f13b4e917/data_generation"
)


class PersonaData(Section):
    """The contrast: replies under 5 trait-eliciting system prompts against 5 trait-suppressing ones."""

    trait: str = Field(description="a file name of the repository's trait_data_extract/, e.g. sycophantic")
    source: str = PERSONA_REPO
    rollouts: int = Field(10, description="sampled replies per question and system prompt (the paper's 10)")
    max_new_tokens: int = Field(512, description="the paper allows 1000; 512 halves the generation time")
    temperature: float = 1.0
    min_trait: float = Field(50, description="a pair is kept when the positive reply scores at least this ...")
    max_negative_trait: float = Field(50, description="... the negative reply below this ...")
    min_coherence: float = Field(50, description="... and both replies at least this coherence")
    batch_size: int = 64
    seed: int = 0


class PersonaJudge(Section):
    model: str = "anthropic/claude-haiku-5.5"
    workers: int = Field(16, description="judge requests in flight at once")


class PersonaSteering(Section):
    """Steering by addition at the input of the site layer, scored on the held-out eval questions."""

    coef: float | None = Field(
        None, description="the added vector is coef times the persona vector; None: the layer step's choice"
    )
    positions: Literal["response", "all"] = Field(
        "response", description="response: the last token of every forward pass, as the paper's eval_steering.sh"
    )
    samples: int = Field(5, description="sampled replies per eval question (20 questions)")
    temperature: float = 1.0
    max_new_tokens: int = 256
    batch_size: int = 100
    seed: int = 0


class PersonaLayerChoice(Section):
    """The paper picks the layer whose vector steers best. Here: the (layer, coef) with the best trait score among
    those whose replies keep a mean coherence of at least `min_coherence`.

    - The coef matters as much as the layer: on Qwen3-8B at coef 2, layer 16 barely steers and layer 24 breaks the
      text (coherence 43), so one coef for every layer would pick a weak layer.
    """

    layers: list[int]
    coefs: list[float] = Field([1.0, 1.5, 2.0, 2.5], description="the paper's steering plots use 0.5 to 2.5")
    min_coherence: float = 75


class PersonaDescribe(Section):
    share: float = 0.9
    min_units: int = 10
    max_units: int = 20
    top_prompts: int = 20
    window: int = 48
    batch_size: int = 16


class PersonaStudyConfig(RunConfig):
    data: PersonaData
    judge: PersonaJudge = PersonaJudge()
    steering: PersonaSteering = PersonaSteering()
    layer_choice: PersonaLayerChoice
    layer: int | None = Field(None, description="the site; None: the layer step's choice")
    writers: list[Writer] = [MlpWriter(), AttnWriter()]
    order: OrderConfig = OrderConfig()
    sweep_sizes: list[int] = [1, 2, 3, 5, 10, 20, 30, 50, 100, 300, 1000, 3000]
    shares: list[float] = [0.9, 0.95, 1.0]
    describe: PersonaDescribe = PersonaDescribe()
    poles: Poles | None = Field(None, description="needed by the ablations step")
    band: BandConfig = BandConfig()
    set_median: SetMedianConfig = SetMedianConfig(sizes=[10, 30, 100, 300, 1000, 3000], arms=["top", "random"])
    batch_size: int = 16
    steps: list[str] | None = None

    def step_dir(self, step: str) -> Path:
        return self.result_dir / step
