"""The shared base of every run config: sections, the model, the writers, and how a run reads its YAML file.

- Values come from two places, and the command line wins:
  - a YAML file given with `--config`, for the settings that distinguish one experiment from another, in git;
  - flags, for one-off changes on top of it, e.g. `--extract.batch-size 8`.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, TypeVar

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


class Section(BaseModel):
    """A typo in a config file should fail, not be ignored."""

    model_config = ConfigDict(extra="forbid")


class HFModel(Section):
    """A native transformers model, loaded with its own chat template (`models.adapters`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    family: Literal["hf"] = "hf"
    name: str = "Qwen/Qwen3-8B"
    revision: str | None = None


def hf_shorthand(value: object) -> object:
    """`model: Qwen/Qwen3-8B` means `{family: hf, name: Qwen/Qwen3-8B}`."""
    return {"family": "hf", "name": value} if isinstance(value, str) else value


ModelConfig = Annotated[HFModel, Field(discriminator="family"), BeforeValidator(hf_shorthand)]


class RunConfig(BaseSettings):
    """What every run has. Experiments subclass it with their own sections."""

    model_config = SettingsConfigDict(extra="forbid", cli_kebab_case=True)

    config: Path | None = Field(None, description="YAML file with defaults for any of the settings below")
    run_id: str = Field("dev", description="names runs/<run_id> (large, ignored) and results/<run_id> (committed)")
    model: ModelConfig = HFModel()
    device: str = "cuda"
    runs_dir: Path = Path("runs")
    results_dir: Path = Path("results")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """An environment variable named `MODEL` or `DEVICE` must not silently override a field."""
        return (init_settings,)

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / self.run_id

    @property
    def result_dir(self) -> Path:
        return self.results_dir / self.run_id


class MlpWriter(Section):
    """MLP neurons: the input of each layer's `down_proj`, `silu(gate) * up`. Unit n writes along column n of W_down."""

    kind: Literal["mlp"] = "mlp"


class AttnWriter(Section):
    """Attention writers: the input of each layer's `o_proj`, every head's value-weighted output side by side.

    - Unit h * head_dim + d is dimension d of head h. It writes along that column of W_O.
    """

    kind: Literal["attn"] = "attn"


Writer = Annotated[MlpWriter | AttnWriter, Field(discriminator="kind")]

Config = TypeVar("Config", bound=RunConfig)


def load_run_config(config_class: type[Config], argv: Sequence[str]) -> Config:
    """The file is read first and handed over as init values, with the flags layered on top."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path)
    known, _ = parser.parse_known_args(argv)
    values = yaml.safe_load(known.config.read_text()) if known.config else {}
    return config_class(_cli_parse_args=list(argv), **(values or {}))
