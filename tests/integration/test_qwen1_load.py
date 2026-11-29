"""Qwen-7B-Chat converted to Qwen2 against Qwen-1's own 2023 code, on the full model. CPU, from saved logits.

- The logits come from two GPU runs (tests/integration/qwen1/README.md):
  - original.py, in an old-transformers environment;
  - converted.py, in the project environment, on the same token ids and in the same dtype.
- Skipped unless both files are in $QWEN1_LOAD_DIR (default runs/qwen1_load).
- Checks, per input:
  - our tokenizer and chat format give Qwen-1's own token ids;
  - the next-token distributions match: KL(original || converted) and the top-1 token.
- The two sides use different attention kernels, so the bar depends on the dtype both ran in (`BARS`).
  - fp32: near-exact logits and the same top-1 everywhere.
  - bf16: rounding moves near-ties, so a share of top-1 agreement, a mean KL and a looser max KL.
  - The bf16 bar was set before the first bf16 run, on 2026-11-29.
"""

import os
from pathlib import Path

import pytest
import torch
from pydantic import BaseModel
from safetensors import safe_open
from safetensors.torch import load_file

RUN = Path(os.environ.get("QWEN1_LOAD_DIR", "runs/qwen1_load"))
FILES = [RUN / "original.safetensors", RUN / "converted.safetensors"]


class Bar(BaseModel):
    min_top1_agreement: float
    max_mean_kl: float
    max_kl: float
    max_logit_diff: float | None
    """None: not checked."""


BARS = {
    "float32": Bar(min_top1_agreement=1.0, max_mean_kl=1e-6, max_kl=1e-5, max_logit_diff=1e-2),
    "bfloat16": Bar(min_top1_agreement=0.98, max_mean_kl=5e-3, max_kl=0.1, max_logit_diff=None),
}

pytestmark = pytest.mark.skipif(
    not all(f.exists() for f in FILES),
    reason=f"no saved logits in {RUN}: run tests/integration/qwen1/original.py and converted.py on a GPU",
)


def dtype_of(path: Path) -> str:
    with safe_open(str(path), "pt") as f:
        return f.metadata()["dtype"]


@pytest.fixture(scope="module")
def runs() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return load_file(str(FILES[0])), load_file(str(FILES[1]))


def inputs(original: dict[str, torch.Tensor]) -> list[int]:
    return sorted(int(k.split(".")[1]) for k in original if k.startswith("ids."))


def kl_per_position(original: torch.Tensor, converted: torch.Tensor) -> torch.Tensor:
    """KL(original || converted) of the next-token distributions, in fp64, one value per position."""
    p, q = original.double().log_softmax(-1), converted.double().log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1)


def test_both_sides_ran_in_the_same_dtype():
    assert dtype_of(FILES[0]) == dtype_of(FILES[1])


def test_our_tokenizer_and_chat_format_give_qwen1s_own_ids(runs):
    original, converted = runs
    for i in inputs(original):
        assert converted[f"ids.{i}"].tolist() == original[f"ids.{i}"].tolist(), f"input {i}"


def test_the_converted_model_gives_the_original_distributions(runs):
    original, converted = runs
    bar = BARS[dtype_of(FILES[0])]
    for i in inputs(original):
        a, b = original[f"logits.{i}"], converted[f"logits.{i}"]
        kl = kl_per_position(a, b)
        agreement = (a.argmax(-1) == b.argmax(-1)).double().mean().item()
        diff = (a - b).abs().max().item()
        print(
            f"input {i}: {len(a)} positions, top-1 agreement {agreement:.3f}, "
            f"KL mean {kl.mean():.2e} max {kl.max():.2e}, max |logit diff| {diff:.2e}"
        )
        assert agreement >= bar.min_top1_agreement, f"input {i}: top-1 agreement {agreement:.3f}"
        assert kl.mean() < bar.max_mean_kl, f"input {i}: mean KL {kl.mean():.2e}"
        assert kl.max() < bar.max_kl, f"input {i}: max KL {kl.max():.2e}"
        if bar.max_logit_diff is not None:
            assert diff < bar.max_logit_diff, f"input {i}: logits differ by {diff:.2e}"
