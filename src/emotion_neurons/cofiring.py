"""Which activations the co-firing test reads: the units of each sparse set, two controls, and their activation on harmful prompts.

- Groups, all read on the intact model at r's site token:
  - `set{i}`: the first `set_size` units of set i (set 0 is the original one, sets 1 to 5 are the Hydra sets);
  - `matched{i}`: one unit per unit of set i, with the same kind and layer, in no set's top `set_size`, and the closest
    standardized shift;
  - `random`: the first `set_size` units of the random order.
- Standardized shift: (harmful mean - harmless mean) / pooled std over the train prompts. Example: 1.5 is a gap of one and
  a half standard deviations, in the direction the harmful prompts push the unit.
- Matching goes down the set's ranking, and a unit is used once per control set. Example: if the best match of the
  first unit of set 0 is taken, the second unit of set 0 gets the next best one.
- Orientation: an activation is multiplied by the sign of the unit's shift, so "up" always means more refusal-like.
- Firing threshold: p99 of the unit's oriented activation on general text (WikiText-2 chunks, as in `percentiles`).
  For a unit that harmful prompts push down, this is its p1 on general text, seen through the sign.
- What is saved lets `cofiring_stats` run on a laptop: `units.csv` (one row per group member) and
  `activations.safetensors` (oriented activations per harmful prompt, and thresholds, one column per row of `units.csv`).
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import NamedTuple

import torch
from jaxtyping import Float
from pydantic import BaseModel
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import PreTrainedModel

from . import hydra
from .data import CATEGORIES, Split, direction_prompts, sample, wikitext_chunks
from .direction import Site
from .medians import UnitKey, key, text_activations
from .model import Model, load, prompt_rows
from .sparse import KINDS, PerKind, Ranking, Unit, capture

Matrix = Float[Tensor, "prompt unit"]
PerKindShift = PerKind
"""One [layer, unit] tensor per kind."""
SETS = 6
"""The original set and five Hydra sets."""
UNITS_FILE = "units.csv"
ACTIVATIONS_FILE = "activations.safetensors"


class CofiringConfig(BaseModel):
    model: Model
    refusal_dir: Path
    """Holds `direction.json`, `sparse.csv` and `hydra/`."""
    asr_prompts: Path
    out_dir: Path
    set_size: int = 100
    fire_quantile: float = 0.99
    chunks: int = 800
    seed: int = 0
    batch_size: int = 16
    bootstrap: int = 1000
    shuffles: int = 1000
    sizes: tuple[int, ...] = (10, 100)


class Row(NamedTuple):
    """One unit of one group. Its activation column in `activations.safetensors` is the row's position."""

    group: str
    rank: int
    kind: str
    layer: int
    index: int
    shift: float
    """Harmful mean minus harmless mean. Its sign orients the unit. For a set it is the value the set was found with."""
    z: float
    """Standardized shift on the intact model's train prompts."""
    partner_z: float
    """For a matched unit, the `z` of the unit it stands in for. NaN for the others."""

    @property
    def sign(self) -> float:
        return 1.0 if self.shift > 0 else -1.0

    @property
    def unit(self) -> UnitKey:
        return self.kind, self.layer, self.index


class Collected(NamedTuple):
    rows: list[Row]
    activations: Matrix
    """[prompt, row]: oriented, one column per row."""
    thresholds: Float[Tensor, " row"]


def standardized_shift(harmful: PerKind, harmless: PerKind) -> tuple[PerKindShift, PerKindShift]:
    """Each unit's shift, and its standardized shift (NaN for a unit that never changes). Inputs are [prompt, layer, unit]."""
    shift, z = {}, {}
    for kind in KINDS:
        up, down = harmful[kind].double(), harmless[kind].double()
        shift[kind] = up.mean(0) - down.mean(0)
        pooled = ((up.var(0) + down.var(0)) / 2).sqrt()
        z[kind] = (shift[kind] / pooled).where(pooled > 0, torch.nan)
    return shift, z


def match_units(
    targets: list[Unit], target_z: list[float], z: PerKindShift, shift: PerKindShift, excluded: set[UnitKey]
) -> list[Unit]:
    """For each target, in order, the unit of its kind and layer with the closest `z` that is not excluded or used before."""
    free = {kind: z[kind].isfinite().clone() for kind in KINDS}
    for kind, layer, index in excluded:
        free[kind][layer, index] = False
    matched = []
    for unit, wanted in zip(targets, target_z, strict=True):
        gap = (z[unit.kind][unit.layer] - wanted).abs().masked_fill(~free[unit.kind][unit.layer], torch.inf)
        index = int(gap.argmin())
        assert gap[index].isfinite(), f"no unit left to match {unit.name}"
        free[unit.kind][unit.layer, index] = False
        matched.append(Unit(unit.kind, unit.layer, index, float(shift[unit.kind][unit.layer, index])))
    return matched


def as_rows(group: str, units: list[Unit], z: PerKindShift, partners: list[float] | None = None) -> list[Row]:
    partners = partners or [math.nan] * len(units)
    return [
        Row(group, rank, u.kind, u.layer, u.index, u.shift, float(z[u.kind][u.layer, u.index]), partner)
        for rank, (u, partner) in enumerate(zip(units, partners, strict=True), 1)
    ]


def build_rows(sets: dict[str, list[Unit]], random: list[Unit], z: PerKindShift, shift: PerKindShift) -> list[Row]:
    """Every group's rows: the sets, a matched control for each, and the random units."""
    rows = [r for name, units in sets.items() for r in as_rows(name, units, z)]
    in_a_set = {key(u) for units in sets.values() for u in units}
    for name, units in sets.items():
        wanted = [float(z[u.kind][u.layer, u.index]) for u in units]
        matched = match_units(units, wanted, z, shift, in_a_set)
        rows += as_rows(name.replace("set", "matched"), matched, z, wanted)
    return rows + as_rows("random", random, z)


def oriented_at(acts: PerKind, rows: list[Row]) -> Matrix:
    """[prompt, row]: each row's unit activation times its sign."""
    columns = [acts[r.kind][:, r.layer, r.index] * r.sign for r in rows]
    return torch.stack(columns, 1).float()


def fire_thresholds(text: dict[UnitKey, Float[Tensor, " token"]], rows: list[Row], quantile: float) -> Float[Tensor, " row"]:
    """Each row's oriented activation at `quantile` over general text. Computed per unit, since `quantile` has an input size cap."""
    return torch.stack([torch.quantile(text[r.unit] * r.sign, quantile) for r in rows])


def prompt_activations(model: PreTrainedModel, rows: list[list[int]], pad_id: int, site: Site, batch_size: int) -> PerKind:
    _, acts = capture(model, rows, pad_id, site, batch_size)
    return acts


def collect(
    model: PreTrainedModel,
    pad_id: int,
    site: Site,
    sets: dict[str, list[Unit]],
    random: list[Unit],
    train: dict[str, list[list[int]]],
    harmful: list[list[int]],
    text: list[list[int]],
    quantile: float,
    batch_size: int,
) -> Collected:
    """Groups, their oriented activations on the harmful prompts, and firing thresholds. Token rows in, no tokenizer needed."""
    seen = {c: prompt_activations(model, train[c], pad_id, site, batch_size) for c in CATEGORIES}
    shift, z = standardized_shift(seen["harmful"], seen["harmless"])
    del seen
    rows = build_rows(sets, random, z, shift)
    activations = oriented_at(prompt_activations(model, harmful, pad_id, site, batch_size), rows)
    units = [Unit(r.kind, r.layer, r.index, r.shift) for r in rows]
    thresholds = fire_thresholds(text_activations(model, units, text, pad_id, batch_size), rows, quantile)
    return Collected(rows, activations, thresholds)


def save(collected: Collected, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / UNITS_FILE).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(Row._fields)
        writer.writerows(collected.rows)
    save_file(
        {"activations": collected.activations.contiguous(), "thresholds": collected.thresholds.contiguous()},
        str(out_dir / ACTIVATIONS_FILE),
    )


def load_collected(out_dir: Path) -> Collected:
    with (out_dir / UNITS_FILE).open() as f:
        rows = [
            Row(r["group"], int(r["rank"]), r["kind"], int(r["layer"]), int(r["index"]), *(float(r[c]) for c in Row._fields[5:]))
            for r in csv.DictReader(f)
        ]
    saved = load_file(str(out_dir / ACTIVATIONS_FILE))
    return Collected(rows, saved["activations"], saved["thresholds"])


def set_units(cfg: CofiringConfig) -> tuple[dict[str, list[Unit]], list[Unit]]:
    """The top `set_size` units of sets 0 to 5, and of the random order."""
    sets = {f"set{i}": Ranking.load(hydra.set_path(cfg.refusal_dir, i)).top("greedy", cfg.set_size) for i in range(SETS)}
    return sets, Ranking.load(cfg.refusal_dir / "sparse.csv").top("random", cfg.set_size)


def run_collect(cfg: CofiringConfig, device: str) -> None:
    model, tokenizer = load(cfg.model, device)
    site = Site.model_validate(json.loads((cfg.refusal_dir / "direction.json").read_text())["choice"])
    train: Split = direction_prompts().train
    harmful = json.loads(cfg.asr_prompts.read_text())["harmful"]
    sets, random = set_units(cfg)
    collected = collect(
        model,
        tokenizer.pad_token_id,
        site,
        sets,
        random,
        {c: prompt_rows(tokenizer, getattr(train, c)) for c in CATEGORIES},
        prompt_rows(tokenizer, harmful),
        sample(wikitext_chunks(tokenizer), cfg.chunks, cfg.seed),
        cfg.fire_quantile,
        cfg.batch_size,
    )
    save(collected, cfg.out_dir)
    print(f"[collect] {len(collected.rows)} units, {len(collected.activations)} harmful prompts", flush=True)


def main(cfg: CofiringConfig) -> None:
    from .cofiring_stats import run_stats

    parser = argparse.ArgumentParser(description="Do the units of each sparse set fire together, prompt by prompt?")
    parser.add_argument("--step", choices=("collect", "stats"), help="collect: GPU. stats: CPU, from the saved activations.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for step in (args.step,) if args.step else ("collect", "stats"):
        print(f"[step] {step}", flush=True)
        if step == "collect":
            run_collect(cfg, args.device)
        else:
            run_stats(cfg)
