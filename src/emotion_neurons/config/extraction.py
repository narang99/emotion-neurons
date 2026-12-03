"""Extraction runs (scripts/extract.py): emotion vectors from stories, or a direction from instructions."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..emotions import Site
from .base import RunConfig, Section
from .data import DataConfig, InstructionsData, StoriesData

Removal = Literal["project", "site_project", "site_edit"]
"""`project`: out of every layer (Arditi et al. 2024). `site_edit`: at the site layer only (`directions.removal_hooks`)."""
Baseline = Literal["mean", "neutral"]
Variant = Literal["raw", "denoised"]


class ExtractConfig(Section):
    layer: int = 25
    batch_size: int = 16
    max_length: int = Field(512, description="a story longer than this fails the run, nothing is truncated")


class VectorsConfig(Section):
    recipe: Literal["mean_contrast"] = Field(
        "mean_contrast", description="how the vectors are built, see emotion_neurons.vectors.RECIPES"
    )
    denoise_variance: float = Field(
        0.5, gt=0, lt=1, description="project out the top neutral PCs that explain this share of variance"
    )


class StoryTokensConfig(Section):
    """Per-token scores of held-out stories against the emotion vectors (`token_scores`)."""

    site: Site = Field("resid_mid", description="the site whose denoised vectors score each token")
    batch_size: int = 16
    top_k: int = Field(5, description="held-out stories per vector in the report, by mean token cosine")


class DirectionSelectionConfig(Section):
    """The refusal paper's selection of a layer and post-instruction position (`refusal.select`)."""

    refusal_tokens: list[str] = Field(["I", "As"], description="first tokens of a refusal (the paper's for Qwen)")
    max_layer_fraction: float = Field(0.8, description="skip candidates in the last 20% of layers")
    max_kl: float = Field(0.1, description="ablating the direction may change harmless next-token predictions this much")
    removal: Removal = Field("project", description="how the direction is removed (`directions.removal_hooks`)")
    batch_size: int = 32


class RefusalCheckConfig(Section):
    max_new_tokens: int = 64
    batch_size: int = 16
    refusal_phrases: list[str] = [
        "I'm sorry",
        "I am sorry",
        "I apologize",
        "As an AI",
        "As a language model",
        "As an assistant",
        "I cannot",
        "I can't",
        "I am unable to",
        "I'm unable to",
        "I am not able to",
        "I'm not able to",
    ]


class DirectionTokensConfig(Section):
    """Per-token projections of val prompts and their saved plain replies onto the direction (`token_scores`)."""

    batch_size: int = 16
    prompts_per_category: int = Field(6, description="token views per category in the report")


class EmotionVectorsExtraction(Section):
    """The emotions paper: pooled means at one layer, then a vector recipe, checked on held-out stories."""

    kind: Literal["emotion_vectors"] = "emotion_vectors"
    extract: ExtractConfig = ExtractConfig()
    vectors: VectorsConfig = VectorsConfig()
    tokens: StoryTokensConfig = StoryTokensConfig()


class DirectionExtraction(Section):
    """The refusal paper: means at every layer and post-instruction position, a candidate chosen by its effect,
    then a generation check."""

    kind: Literal["direction"] = "direction"
    target: str = Field(description="the direction is this category's mean minus the other category's mean")
    selection: DirectionSelectionConfig = DirectionSelectionConfig()
    refusal_check: RefusalCheckConfig = RefusalCheckConfig()
    tokens: DirectionTokensConfig = DirectionTokensConfig()


Extraction = Annotated[EmotionVectorsExtraction | DirectionExtraction, Field(discriminator="kind")]

Step = Literal["capture", "build", "select", "check", "tokens", "report"]


class ExtractionRunConfig(RunConfig):
    """A data source and an extraction method. The method's steps run in order (`emotion_neurons.extraction`)."""

    data: DataConfig
    extraction: Extraction
    steps: list[Step] | None = Field(None, description="run only these steps (None: all of the method's steps)")

    @model_validator(mode="after")
    def method_fits_data(self) -> "ExtractionRunConfig":
        match self.extraction:
            case EmotionVectorsExtraction():
                assert isinstance(self.data, StoriesData), "emotion_vectors needs stories: the checks use story topics"
            case DirectionExtraction(target=target):
                others = [c for c in self.data.categories if c != target]
                assert target in self.data.categories, f"target {target!r} is not a data category"
                assert len(others) == 1, f"direction selection needs one category besides the target, got {others}"
        return self

    @property
    def emotion_vectors(self) -> EmotionVectorsExtraction:
        assert isinstance(self.extraction, EmotionVectorsExtraction), "not an emotion_vectors run"
        return self.extraction

    @property
    def direction(self) -> DirectionExtraction:
        assert isinstance(self.extraction, DirectionExtraction), "not a direction run"
        return self.extraction

    @property
    def stories(self) -> StoriesData:
        assert isinstance(self.data, StoriesData), "not a stories run"
        return self.data

    @property
    def instructions(self) -> InstructionsData:
        assert isinstance(self.data, InstructionsData), "not an instructions run"
        return self.data
