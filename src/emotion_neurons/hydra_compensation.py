"""`refusal-qwen3-hydra-compensation`: measure the compensation of the top writers, then reply under six clamps.

- `Setup` loads the model, the pool layout, the clamp values, r̂ and the held-out prompts.
- `measure` clamps the top k units and reads every unit's write along r̂ (`refusal_hydra`), for the top set and for
  matched random sets.
- `condition_sets` names the clamped sets of the causal check. `reply_all` generates under each, greedy.
"""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from jaxtyping import Int
from safetensors.torch import load_file
from torch import Tensor

from .ablation import SetAblation, set_ablation
from .config import DirectionSetRunConfig, HydraCompensationConfig, Replacement, ResidPreSite
from .directions import generate
from .models import adapter_for
from .pool import pool_replacement, stored_blocks
from .refusal_hydra import (
    Resampler,
    block_changes,
    compensation_numbers,
    downstream_mask,
    group_rows,
    group_sums,
    head_groups,
    ranked_changes,
    read_resid_along,
    read_site,
    residual_numbers,
    selection_check,
    unit_names,
    unit_writes_along,
)
from .refusal_dissection import matched_random_units

Flat = Int[Tensor, " k"]


class Setup:
    def __init__(self, cfg: HydraCompensationConfig):
        self.cfg = cfg
        order_cfg = DirectionSetRunConfig.model_validate(yaml.safe_load(cfg.atlas_config.read_text()))
        assert isinstance(order_cfg.site, ResidPreSite)
        self.site, self.position = order_cfg.site, order_cfg.position
        orders = load_file(str(cfg.orders))
        blocks = stored_blocks(orders)
        assert blocks is not None
        self.blocks = blocks
        self.order = orders["greedy/order"]
        self.adapter = adapter_for(order_cfg.model)
        self.model, self.tokenizer = self.adapter.load("cuda")
        self.head_dim = self.model.config.head_dim
        self.pad_id = self.tokenizer.pad_token_id
        r = load_file(str(cfg.r_file))["direction"].double()
        self.along = r / r.norm()
        self.unit_writes = unit_writes_along(self.model, self.adapter, blocks, self.along)
        self.medians = pool_replacement(
            Replacement(mlp=cfg.thresholds_mlp, attn=cfg.thresholds_attn, value=cfg.clamp_value), blocks
        )
        assert self.medians.isfinite().all()
        texts = json.loads(cfg.prompts.read_text())
        self.prompt_texts = texts
        self.heldout = {
            name: [
                self.tokenizer(self.adapter.chat_prompt(self.tokenizer, t), add_special_tokens=False)["input_ids"]
                for t in rows
            ]
            for name, rows in texts.items()
        }
        self.tokens = self.heldout["harmful"] + self.heldout["harmless"]
        self.labels = torch.tensor([True] * len(self.heldout["harmful"]) + [False] * len(self.heldout["harmless"]))

    def clamp(self, flat: Flat) -> SetAblation:
        return set_ablation(flat, self.blocks, self.medians)

    def read(self, flat: Flat | None):
        clamp = None if flat is None else self.clamp(flat)
        return read_site(
            self.model, self.adapter, self.tokens, self.site, self.position, self.along, self.unit_writes,
            clamp, self.pad_id, self.cfg.capture_batch_size,
        )

    def read_resid(self, flat: Flat | None) -> Tensor:
        clamp = None if flat is None else self.clamp(flat)
        return read_resid_along(
            self.model, self.adapter, self.tokens, self.site.stop_layer, self.position, self.along,
            clamp, self.pad_id, self.cfg.capture_batch_size,
        )


def top_units(setup: Setup) -> Flat:
    return setup.order[: setup.cfg.k]


def compensating_units(rose: Flat, k: int) -> Flat:
    return rose[:k]


def measure(setup: Setup, log) -> tuple[dict, Flat]:
    """Direct, total and compensation for the top set and for matched random sets; the compensating units."""
    cfg, top = setup.cfg, top_units(setup)
    resampler = Resampler(setup.labels, cfg.bootstrap_draws, cfg.seed)
    intact = setup.read(None)
    log("intact read")
    clamped = setup.read(top)
    log("top clamped read")
    allowed = downstream_mask(setup.blocks, top)
    weights = resampler.point.float()
    change = weights @ clamped.writes - weights @ intact.writes
    assert abs(float(change[top].sum()) + float((weights @ intact.writes)[top].sum())) < 1e-2
    rose, fell = ranked_changes(change, allowed, cfg.listed_units)
    heads, head_names = head_groups(setup.blocks, setup.head_dim)
    head_change = torch.stack([change[g].sum() for g in heads]).float()
    head_allowed = torch.tensor([bool(allowed[g].any()) for g in heads])
    head_rose, head_fell = ranked_changes(head_change, head_allowed, cfg.listed_heads)

    def unit_table(flat: Flat) -> list[dict]:
        groups = [flat[i : i + 1] for i in range(len(flat))]
        return group_rows(group_sums(intact.writes, clamped.writes, groups), resampler, unit_names(flat, setup.blocks, setup.head_dim))

    def head_table(picked: Flat) -> list[dict]:
        groups = [heads[i] for i in picked.tolist()]
        return group_rows(group_sums(intact.writes, clamped.writes, groups), resampler, [head_names[i] for i in picked.tolist()])

    result = {
        "top_units": unit_table(top),
        "top_set": compensation_numbers(intact, clamped, top, top, resampler),
        "raised": unit_table(rose),
        "lowered": unit_table(fell),
        "heads_raised": head_table(head_rose),
        "heads_lowered": head_table(head_fell),
        "compensating_set": unit_table(compensating_units(rose, cfg.k)),
        "change_by_block": block_changes(change, setup.blocks),
        "selection_check": selection_check(intact.writes, clamped.writes, setup.labels, allowed, cfg.k),
        "downstream_units": int(allowed.sum()),
        "upstream_change_max_abs": float(change[~allowed & ~torch.isin(torch.arange(len(change)), top)].abs().max()),
    }
    log("top set analysed")
    result["random_sets"] = random_controls(setup, intact, resampler, top, log)
    return result, compensating_units(rose, cfg.k)


def random_controls(setup: Setup, intact, resampler: Resampler, top: Flat, log) -> list[dict]:
    rows = []
    intact_resid = intact.resid_along
    for seed in range(setup.cfg.random_seeds):
        units = matched_random_units(top, setup.blocks, top, seed)
        resid = setup.read_resid(units)
        direct = intact.writes[:, units].double().sum(1)
        rows.append({"seed": seed, "flat": units.tolist(), **residual_numbers(intact_resid, resid, direct, resampler)})
        log(f"random set {seed}")
    return rows


def condition_sets(setup: Setup, compensating: Flat) -> dict[str, Flat | None]:
    k, top = setup.cfg.k, top_units(setup)
    random = matched_random_units(top, setup.blocks, top, 0)
    return {
        "intact": None,
        "top": top,
        "top_plus_compensating": torch.cat([top, compensating]),
        "top_plus_ranks_11_to_20": torch.cat([top, setup.order[k : 2 * k]]),
        "top_plus_random": torch.cat([top, random]),
        "compensating_alone": compensating,
    }


def reply_all(setup: Setup, sets: dict[str, Flat | None], runs: Path, log) -> None:
    runs.mkdir(parents=True, exist_ok=True)
    for name, flat in sets.items():
        path = runs / f"replies_{name}.json"
        if path.exists():
            continue
        replies = {}
        for category, rows in setup.heldout.items():
            with nullcontext() if flat is None else setup.clamp(flat).applied(setup.model, setup.adapter):
                replies[category] = generate(setup.model, setup.tokenizer, rows, setup.cfg.generation)
        path.write_text(json.dumps({name: replies}, indent=1) + "\n")
        log(f"replied {name}")
