"""Per-story pooled sums of hooked sites, and the per-story means built from them.

- A run keeps sums, not activations: averages, differences and the MLP's write are all linear in them.
- The capture step of `extraction.emotion_vectors` writes `<site>/<early|late>` sums and `counts` [story, 2].
  - late: the example set's rendered positions; early: the other real tokens.
"""

from pathlib import Path

import torch
from einops import einsum
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor

from ..emotions import HOOKED_SITES, RANGES, Site

StoryMeans = dict[Site, Float[Tensor, "story dim"]]


def pooled_sums(
    acts: dict[Site, Float[Tensor, "batch seq dim"]], attention_mask: Int[Tensor, "batch seq"], late: Bool[Tensor, "batch seq"]
) -> tuple[dict[str, Float[Tensor, "batch dim"]], Int[Tensor, "batch 2"]]:
    """fp32 sums per site and range, and the token count per range (early, late).

    - `late` marks each row's late positions (an example set's `Rendered.positions`).
    - Early is every other real token. Padding is in neither range.
    """
    real = attention_mask.bool()
    ranges = {"early": real & ~late, "late": real & late}
    sums = {
        f"{site}/{name}": einsum(acts[site].float(), mask.float(), "batch seq dim, batch seq -> batch dim")
        for site in HOOKED_SITES
        for name, mask in ranges.items()
    }
    counts = torch.stack([ranges[name].sum(1) for name in RANGES], 1)
    return sums, counts


def late_means(run_dir: Path) -> StoryMeans:
    """Mean over each story's late tokens, in fp64. mlp_out = resid_post - resid_mid, exact."""
    sums = load_file(str(run_dir / "sums.safetensors"))
    late = sums["counts"][:, 1:2].double()
    means: StoryMeans = {site: sums[f"{site}/late"].double() / late for site in HOOKED_SITES}
    means["mlp_out"] = means["resid_post"] - means["resid_mid"]
    return means
