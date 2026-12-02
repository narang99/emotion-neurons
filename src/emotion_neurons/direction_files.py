"""The safetensors files of a refusal direction run (`extraction.direction`), as typed classes.

- Callers pass a directory. Each class owns its filename and its keys.
- The keys and dtypes are the ones the run wrote before these classes, so older runs still load.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Self

import torch
from jaxtyping import Float
from safetensors.torch import load_file, save_file
from torch import Tensor

PositionLayerVectors = Float[Tensor, "position layer d_model"]
StackedMeans = Float[Tensor, "category position layer d_model"]
Vector = Float[Tensor, " d_model"]


@dataclass(frozen=True)
class TrainMeans:
    """runs/<run_id>/means.safetensors: the resid_pre mean of each category's train prompts, fp64."""

    FILENAME: ClassVar[str] = "means.safetensors"
    of: dict[str, PositionLayerVectors]  # category -> mean

    def stacked(self, categories: list[str]) -> StackedMeans:
        return torch.stack([self.of[c] for c in categories])

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        save_file({c: m.contiguous() for c, m in self.of.items()}, str(directory / self.FILENAME))

    @classmethod
    def load(cls, directory: Path) -> Self:
        return cls(of=load_file(str(directory / cls.FILENAME)))


@dataclass(frozen=True)
class DirectionCandidates:
    """results/<run_id>/direction.safetensors, fp32.

    - `build` writes the candidates; `select` writes the file again with the chosen `direction` added.
    """

    FILENAME: ClassVar[str] = "direction.safetensors"
    diffs: PositionLayerVectors  # the target's difference of means at every position and layer
    means: StackedMeans
    direction: Vector | None = None

    def with_direction(self, direction: Vector) -> Self:
        return replace(self, direction=direction)

    def chosen(self) -> Vector:
        assert self.direction is not None, f"no direction in {self.FILENAME}; run the select step first"
        return self.direction

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        tensors = {"diffs": self.diffs, "means": self.means}
        if self.direction is not None:
            tensors["direction"] = self.direction
        save_file({k: v.float().cpu().contiguous() for k, v in tensors.items()}, str(directory / self.FILENAME))

    @classmethod
    def load(cls, directory: Path) -> Self:
        t = load_file(str(directory / cls.FILENAME))
        return cls(diffs=t["diffs"], means=t["means"], direction=t.get("direction"))
