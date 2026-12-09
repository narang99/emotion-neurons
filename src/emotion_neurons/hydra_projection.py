"""`refusal-qwen3-hydra-projection`: r' of the clamped model, its reranked writers, and their summed contribution.

- r' is r fitted again while the original top k writers are clamped: harmful minus harmless mean of the read residual
  over the train prompts (as `refusal-qwen3-hydra-heldout`).
- Rerank: the writers of layers 0 to 21, outside the clamped set, ranked by greedy rebuild of r' from their shifts.
- Summed contribution of a writer set: the sum over its units of output column times the unit's harmful minus
  harmless activation shift. The shift comes from the train prompts of the clamped model or of the intact model.
- Arms: the direction of each set is normalised and projected out of the intact model at every layer and token.
"""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor

from .config import DirectionSetRunConfig, HydraProjectionConfig
from .datasets import example_set
from .direction_sets import capture_site, writer_weights
from .directions import ablation_hooks, generate, hooked
from .hydra_compensation import Setup
from .models import writer_projection
from .pool import offsets, writer_of
from .refusal_ablation import cosine
from .refusal_dissection import matched_random_units
from .refusal_hydra import unit_names
from .sparse import greedy_set

Vector = Float[Tensor, " d_model"]
Flat = Int[Tensor, " k"]
SHIFT_SOURCES = ("clamped_shift", "intact_shift")


class TrainSplit:
    def __init__(self, setup: Setup, order_cfg: DirectionSetRunConfig):
        examples = example_set(order_cfg.data)
        self.order_cfg = order_cfg
        self.rendered, self.labels = {}, {}
        for split in ("train", "val"):
            rows = [e for e in examples.examples() if e.split == split]
            self.rendered[split] = [examples.render(e, setup.tokenizer, setup.adapter) for e in rows]
            self.labels[split] = torch.tensor([e.category == order_cfg.target for e in rows])


def harmful_minus_harmless(values: Tensor, labels: Tensor) -> Tensor:
    return values[labels].mean(0, dtype=torch.float64) - values[~labels].mean(0, dtype=torch.float64)


def val_auroc(vector: Vector, resid: Tensor, labels: Bool[Tensor, " prompt"]) -> float:
    scores = resid @ (vector / vector.norm())
    gaps = scores[labels, None] - scores[None, ~labels]
    return float(((gaps > 0).double() + 0.5 * (gaps == 0)).mean())


def capture(setup: Setup, split: TrainSplit, name: str, clamp):
    cfg = split.order_cfg
    with nullcontext() if clamp is None else clamp.applied(setup.model, setup.adapter):
        return capture_site(
            setup.model, setup.adapter, split.rendered[name], cfg.site, cfg.position, setup.pad_id, cfg.batch_size
        )


def rerank(weights: Tensor, shift: Tensor, target: Vector, clamped: Flat, k: int) -> Flat:
    parts = weights * shift.float()
    parts[:, clamped] = 0
    order = greedy_set(parts, target.float(), k).order
    assert len(order) == k and not torch.isin(order, clamped).any()
    return order


def unit_columns(setup: Setup, flat: Flat) -> Float[Tensor, "d_model k"]:
    starts = offsets(setup.blocks)
    columns = []
    for f in flat.tolist():
        b = next(i for i, stop in enumerate(starts[1:]) if f < stop)
        block = setup.blocks[b]
        weight = writer_projection(setup.adapter, setup.model, writer_of(block.writer), block.layer).weight
        columns.append(weight[:, f - starts[b]].double().cpu())
    return torch.stack(columns, 1)


def summed_contribution(setup: Setup, flat: Flat, shift: Tensor) -> Vector:
    return unit_columns(setup, flat) @ shift[flat].double()


def original_ranks(order: Tensor, flat: Flat) -> list[int | None]:
    position = {int(f): i + 1 for i, f in enumerate(order.tolist())}
    return [position.get(int(f)) for f in flat.tolist()]


def sets_of_units(setup: Setup, new: Flat, cfg: HydraProjectionConfig) -> dict[str, Flat]:
    """The unit sets whose summed contributions are projected out: the new top set and its controls."""
    k, top = cfg.k, setup.order[: cfg.k]
    later = setup.order[k : 2 * k]
    taken = torch.cat([top, new, later])
    sets = {"new": new, "ranks_11_to_20": later}
    for seed in range(cfg.random_seeds):
        sets[f"random_{seed}"] = matched_random_units(new, setup.blocks, taken, seed)
    return sets


def describe(setup: Setup, flat: Flat, extra: dict[str, Tensor] | None = None) -> list[dict]:
    rows = unit_names(flat, setup.blocks, setup.head_dim)
    ranks = original_ranks(setup.order, flat)
    for i, row in enumerate(rows):
        row["original_rank"] = ranks[i]
        for key, values in (extra or {}).items():
            row[key] = round(float(values[flat[i]]), 4)
    return rows


def measure_directions(setup: Setup, cfg: HydraProjectionConfig, log) -> tuple[dict, dict[str, Vector | None]]:
    """Steps 1 to 3: r', the reranked set, and the summed contribution of every set under both shift sources."""
    order_cfg = DirectionSetRunConfig.model_validate(yaml.safe_load(cfg.atlas_config.read_text()))
    split = TrainSplit(setup, order_cfg)
    top = setup.order[: cfg.k]
    clamp = setup.clamp(top)
    clamped_train, clamped_val = capture(setup, split, "train", clamp), capture(setup, split, "val", clamp)
    intact_train = capture(setup, split, "train", None)
    log("captures done")
    r = load_file(str(cfg.r_file))["direction"].double()
    r_prime = harmful_minus_harmless(clamped_train.resid, split.labels["train"])
    shifts = {
        "clamped_shift": harmful_minus_harmless(clamped_train.acts, split.labels["train"]),
        "intact_shift": harmful_minus_harmless(intact_train.acts, split.labels["train"]),
    }
    del clamped_train, intact_train
    direction_record = {
        "cosine_with_r": cosine(r_prime, r),
        "norm": float(r_prime.norm()),
        "norm_of_r": float(r.norm()),
        "norm_ratio": float(r_prime.norm() / r.norm()),
        "val_auroc": val_auroc(r_prime, clamped_val.resid, split.labels["val"]),
        "val_auroc_of_r_on_clamped": val_auroc(r, clamped_val.resid, split.labels["val"]),
    }
    log(f"r prime {direction_record}")
    weights = writer_weights(setup.model, setup.adapter, setup.blocks)
    new = rerank(weights, shifts["clamped_shift"], r_prime, top, cfg.k)
    del weights
    sets = sets_of_units(setup, new, cfg)
    tag = torch.tensor([row["flat"] for row in json.loads(cfg.tag_writers.read_text())])
    compensating = torch.tensor([row["flat"] for row in json.loads(cfg.compensating.read_text())])
    record = {
        "r_prime": direction_record,
        "new_top": describe(setup, new, {"clamped_shift": shifts["clamped_shift"], "intact_shift": shifts["intact_shift"]}),
        "overlap_with_tag": sorted(set(new.tolist()) & set(tag.tolist())),
        "overlap_with_compensating": sorted(set(new.tolist()) & set(compensating.tolist())),
        "tag_top": tag.tolist(),
        "compensating": compensating.tolist(),
        "sets": {name: describe(setup, flat) for name, flat in sets.items()},
        "vectors": {},
    }
    vectors: dict[str, Vector | None] = {"intact": None, "r": r, "r_prime": r_prime}
    for name, flat in sets.items():
        for source in SHIFT_SOURCES:
            summed = summed_contribution(setup, flat, shifts[source])
            vectors[f"{name}_{source}"] = summed
            record["vectors"][f"{name}_{source}"] = {
                "norm": float(summed.norm()),
                "cosine_with_r": cosine(summed, r),
                "cosine_with_r_prime": cosine(summed, r_prime),
            }
    return record, vectors


def reply_arms(setup: Setup, vectors: dict[str, Vector | None], runs: Path, log) -> None:
    """Greedy replies to every held-out prompt with each arm's unit direction projected out of the intact model."""
    runs.mkdir(parents=True, exist_ok=True)
    for name, vector in vectors.items():
        path = runs / f"replies_{name}.json"
        if path.exists():
            continue
        unit = None if vector is None else (vector / vector.norm()).to(setup.model.device, setup.model.dtype)
        replies = {}
        for category, rows in setup.heldout.items():
            with hooked([] if unit is None else ablation_hooks(setup.model, unit)):
                replies[category] = generate(setup.model, setup.tokenizer, rows, setup.cfg.generation)
        path.write_text(json.dumps({name: replies}, indent=1) + "\n")
        log(f"replied {name}")
