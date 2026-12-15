"""The Hydra rounds: ablate the top units of the sparse set, and see which units then make up the refusal direction.

Set 0 is the sparse set of r. Round i = 1 to `rounds` starts from the original model:

1. The top `set_size` units of sets 0 to i - 1 are set to their median. The medians are read on the intact model.
2. r_i: the harmful minus harmless mean, at the same site as r. The site is not selected again.
3. Set i: the greedy order of the units that rebuild r_i. An ablated unit has no shift, so it cannot return.

Files in `hydra/`:
- `set{i}.csv`: the order. It is written last, so it marks the round as done.
- `r{i}.safetensors`: r_i.
- `cosines.json`: the cosines between r and the summed write of each set's top `set_size` units, and between r and every r_i.

The ablation is only for finding the sets. Their directions are tested on the intact model, by the arms in `refusal.py`.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from jaxtyping import Float
from pydantic import BaseModel
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from . import sparse
from .data import sample, wikitext_chunks
from .medians import key, set_to_median, unit_medians
from .sparse import Ranking, Unit

Direction = Float[Tensor, " d_model"]


class HydraConfig(BaseModel):
    """What to run. `rounds=0` turns Hydra off."""

    rounds: int = 5
    set_size: int = 10
    """Units ablated per set, and summed for the cosines."""
    ks: list[int] = [10, 20, 50, 100, 300]
    """ASR arms `hydra{i}_top{k}`: the summed write of set i's first k units, for every round."""
    greedy_steps: int = 1000
    """Units ranked per set."""
    recomputed_r: bool = True
    """ASR arms `hydra{i}_r`: r_i, for every round."""


def set_path(out_dir: Path, i: int) -> Path:
    return out_dir / "hydra" / f"set{i}.csv" if i else out_dir / "sparse.csv"


def r_path(out_dir: Path, i: int) -> Path:
    return out_dir / "hydra" / f"r{i}.safetensors" if i else out_dir / "direction.safetensors"


def load_direction(path: Path) -> Direction:
    return load_file(str(path))["direction"].double()


def units_before(out_dir: Path, i: int, set_size: int) -> list[Unit]:
    """The top units of sets 0 to i - 1: what is ablated in round i."""
    return [u for j in range(i) for u in Ranking.load(set_path(out_dir, j)).top("greedy", set_size)]


@contextmanager
def ablated(
    units: list[Unit],
    median_chunks: int,
    seed: int,
    batch_size: int,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> Iterator[None]:
    """The units at their median over WikiText-2 chunks, which are read first, on the intact model."""
    rows = sample(wikitext_chunks(tokenizer), median_chunks, seed)
    medians = unit_medians(model, units, rows, tokenizer.pad_token_id, batch_size)
    with set_to_median(model, units, medians):
        yield


def save_round(out_dir: Path, i: int, gone: list[Unit], ranking: Ranking, r_i: Direction) -> None:
    assert not {key(u) for u in gone} & {key(u) for u in ranking.greedy}, "an ablated unit came back"
    set_path(out_dir, i).parent.mkdir(exist_ok=True)
    save_file({"direction": r_i.float()}, str(r_path(out_dir, i)))
    ranking.save(set_path(out_dir, i))


def cosines(directions: list[Direction]) -> list[list[float]]:
    unit = F.normalize(torch.stack(directions), dim=-1)
    return (unit @ unit.T).tolist()


def save_cosines(model: PreTrainedModel, out_dir: Path, cfg: HydraConfig) -> None:
    rounds = range(cfg.rounds + 1)
    recomputed = [load_direction(r_path(out_dir, i)) for i in rounds]
    writes = [sparse.summed_write(model, Ranking.load(set_path(out_dir, i)).top("greedy", cfg.set_size)) for i in rounds]
    out = {
        "sets": {"names": ["r", *(f"set{i}" for i in rounds)], "cosines": cosines([recomputed[0], *writes])},
        "recomputed_r": {"names": ["r", *(f"r{i}" for i in rounds[1:])], "cosines": cosines(recomputed)},
    }
    (out_dir / "hydra" / "cosines.json").write_text(json.dumps(out, indent=1) + "\n")


def directions(model: PreTrainedModel, out_dir: Path, cfg: HydraConfig) -> dict[str, Direction]:
    """The directions to test, by arm name."""
    found = {}
    for i in range(1, cfg.rounds + 1):
        ranking = Ranking.load(set_path(out_dir, i))
        found |= {f"hydra{i}_top{k}": sparse.summed_write(model, ranking.top("greedy", k)) for k in cfg.ks}
        if cfg.recomputed_r:
            found[f"hydra{i}_r"] = load_direction(r_path(out_dir, i))
    return found
