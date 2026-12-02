"""What every script of the unit pipeline shares: the model, the prompts of the behaviour, and the saved order.

- `Study` loads the model once and renders the train and val prompts per category.
- The order step (scripts/sparse_set.py) writes `order/orders.safetensors`. Every later step reads it:
  - `direction`: r at the site, recomputed from the train prompts;
  - `pool/*`: the block layout of the pool (`pool.blocks_tensors`);
  - `greedy/order`, `greedy/rebuilt`, `random/order`: flat unit indices, and the share of r rebuilt per greedy step;
  - `shift`: Δ_n of every unit (`decompose.unit_shifts`);
  - `target_mean`, `other_mean`: each unit's raw mean value over the target and the other train prompts;
  - `other_resid_mean`: the other category's mean stream at the site, the reference of a `site_edit`.
"""

from pathlib import Path

import torch
from jaxtyping import Float, Int
from safetensors.torch import load_file
from torch import Tensor

from .behaviours.refusal import HookMaker, removal
from .config import DirectionStudyConfig, RefusalBehaviour
from .datasets import Rendered, example_set, render_split
from .decompose import SiteCapture, capture_site, effective_columns
from .directions import SiteReference
from .models import adapter_for
from .pool import Block, stored_blocks


class SavedOrder:
    def __init__(self, path: Path):
        self.tensors = load_file(str(path))
        self.blocks: list[Block] = stored_blocks(self.tensors)
        self.direction: Float[Tensor, " d_model"] = self.tensors["direction"].double()
        self.shift: Float[Tensor, " unit"] = self.tensors["shift"].double()
        self.greedy: Int[Tensor, " step"] = self.tensors["greedy/order"]
        self.random: Int[Tensor, " unit"] = self.tensors["random/order"]
        self.other_resid_mean: Float[Tensor, " d_model"] | None = self.tensors.get("other_resid_mean")

    def arm(self, name: str, k: int, offset: int) -> Int[Tensor, " k"]:
        """The units of one arm of size k: greedy ranks 0 to k - 1, ranks offset to offset + k - 1, or random."""
        match name:
            case "top":
                return self.greedy[:k]
            case "from_offset":
                return self.greedy[offset : offset + k]
            case "random":
                return self.random[:k]
        raise ValueError(name)

    def arm_fits(self, name: str, k: int, offset: int) -> bool:
        return len(self.arm(name, k, offset)) == k


class Study:
    def __init__(self, cfg: DirectionStudyConfig, load_model: bool = True):
        self.cfg = cfg
        self.adapter = adapter_for(cfg.model)
        if load_model:
            self.model, self.tokenizer = self.adapter.load(cfg.device)
        else:
            self.model, self.tokenizer = None, self.adapter.load_tokenizer()
        assert isinstance(cfg.behaviour, RefusalBehaviour), "only refusal studies read instruction prompts"
        self.behaviour = cfg.behaviour
        prompts = example_set(self.behaviour.data)
        self.train: dict[str, list[Rendered]] = render_split(prompts, "train", self.tokenizer, self.adapter)
        self.val: dict[str, list[Rendered]] = render_split(prompts, "val", self.tokenizer, self.adapter)

    @property
    def target(self) -> str:
        return self.behaviour.target

    @property
    def other(self) -> str:
        return self.behaviour.other

    def val_ids(self, category: str) -> list[list[int]]:
        return [r.input_ids for r in self.val[category]]

    def capture(self, rendered: list[Rendered]) -> SiteCapture:
        site = self.cfg.site
        return capture_site(
            self.model,
            self.adapter,
            rendered,
            site.layer,
            self.cfg.writers,
            site.position,
            self.tokenizer.pad_token_id,
            self.cfg.batch_size,
        )

    def columns(self, blocks: list[Block]) -> Float[Tensor, "d_model unit"]:
        return effective_columns(self.model, self.adapter, blocks, self.cfg.site.layer)

    def remove(self, direction: Float[Tensor, " d_model"], order: SavedOrder) -> HookMaker:
        """Hooks that remove `direction` from the stream, as the behaviour's `removal` says."""
        site = None
        if order.other_resid_mean is not None:
            site = SiteReference(self.cfg.site.layer, order.other_resid_mean)
        return removal(self.model, self.behaviour.removal, direction, site)

    def saved_order(self) -> SavedOrder:
        return SavedOrder(self.cfg.step_dir("order") / "orders.safetensors")

    def free_gpu(self) -> None:
        torch.cuda.empty_cache()
