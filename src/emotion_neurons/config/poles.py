"""Unit poles over general text (scripts/poles.py), and the values an ablation puts in place of a unit."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .base import MlpWriter, RunConfig, Section, Writer
from .data import TextSample


class AllTokensMean(Section):
    """The mean over every kept token, tails included. It fits an ablation that replaces every value."""

    kind: Literal["all"] = "all"


class BandMean(Section):
    """The mean over the values strictly between quantiles `low` and `high`.

    - It fits a band ablation, which replaces only those values and keeps the tails.
    - The all-token mean would count the tails a second time and shift the neuron's mean output.
    """

    kind: Literal["band"] = "band"
    low: float
    high: float


MeanConfig = Annotated[AllTokensMean | BandMean, Field(discriminator="kind")]


class PolesConfig(TextSample):
    """The poles of a neuron: at or below its p3, or at or above its p97, over general text."""

    quantiles: list[float] = [0.03, 0.97]
    mean: MeanConfig = Field(AllTokensMean(), description="what mean ablation puts in place of a neuron's value")

    @model_validator(mode="after")
    def band_mean_uses_quantiles(self) -> "PolesConfig":
        match self.mean:
            case BandMean(low=low, high=high):
                assert {low, high} <= set(self.quantiles), f"band mean ({low}, {high}) needs both in quantiles {self.quantiles}"
        return self


class PolesRunConfig(RunConfig):
    layers: list[int] = Field([25], description="every unit of the writer in each of these layers")
    writer: Writer = Field(MlpWriter(), description="which units: MLP neurons or attention writers")
    poles: PolesConfig = PolesConfig()


class AllPositions(Section):
    """Every position of a row may be ablated."""

    kind: Literal["all"] = "all"


class SkipFirst(Section):
    """The first `count` positions of each row stay intact.

    - The poles leave these positions out (`TextSample.skip_first`), so their thresholds and means do not fit there.
    - Position 0 is the attention sink: a change there reaches every later position through attention.
    """

    kind: Literal["skip_first"] = "skip_first"
    count: int = 4


PositionsConfig = Annotated[AllPositions | SkipFirst, Field(discriminator="kind")]


class BandPoles(Section):
    """A band of a poles.py run: values strictly between `low` and `high` are ablated (`ablation`)."""

    thresholds: Path
    low: str
    high: str
    replacement: str = Field(
        "mean",
        description="the stored tensor in-band values get: `mean`, a quantile such as `p50`, or `replacement` of a learned band",
    )
