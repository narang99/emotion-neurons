"""Qwen-7B-Chat converted to Qwen2 against Qwen-1's own 2023 code, on the full model. CPU, from saved logits.

- The logits come from two GPU runs (tests/integration/qwen1/README.md):
  - original.py, in an old-transformers environment;
  - converted.py, in the project environment, on the same token ids and in the same dtype.
- Skipped unless both files are in $QWEN1_LOAD_DIR (default runs/qwen1_load).
- Checks:
  - our tokenizer and chat format give Qwen-1's own token ids, per input;
  - the next-token distributions match: KL(original || converted) per input, the top-1 token over all positions.
- The two sides use different attention kernels, so the bar depends on the dtype both ran in (`BARS`).
  - fp32: near-exact logits and the same top-1 everywhere.
  - bf16: rounding moves near-ties, so a share of top-1 agreement, a mean KL and a looser max KL.
  - Top-1 agreement counts a tie in the original as agreement (`top1_agreement`).
- The bf16 bar was set before the first bf16 run, on 2026-11-29. That run changed how top-1 is counted, not the bar:
  - both argmax flips were exact ties in the original (17.500 and 17.500), so ties now count as agreement;
  - agreement is pooled: the same model with sdpa against eager attention flips one near-tie in a 27-position input.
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

needs_runs = pytest.mark.skipif(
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


def top1_agreement(original: torch.Tensor, converted: torch.Tensor) -> float:
    """Share of positions where the converted model's top token is also at the original's maximum.

    A tie in the original counts as agreement, whichever tied token the converted model picks.
    bf16 logits near 17 are 0.125 apart, so ties happen: 12 of 341 positions in the first run.
    Example: original logits [17.5, 17.5, 3.0] and converted [17.5, 17.625, 3.0] agree, though argmax gives 0 and 1.
    """
    picked = original.gather(-1, converted.argmax(-1, keepdim=True))
    return (picked == original.max(-1, keepdim=True).values).double().mean().item()


def test_a_tie_in_the_original_counts_as_agreement():
    original = torch.tensor([[17.5, 17.5, 3.0], [1.0, 2.0, 3.0]])
    converted = torch.tensor([[17.5, 17.625, 3.0], [3.0, 2.0, 1.0]])
    assert top1_agreement(original, converted) == 0.5


@needs_runs
def test_both_sides_ran_in_the_same_dtype():
    assert dtype_of(FILES[0]) == dtype_of(FILES[1])


@needs_runs
def test_our_tokenizer_and_chat_format_give_qwen1s_own_ids(runs):
    original, converted = runs
    for i in inputs(original):
        assert converted[f"ids.{i}"].tolist() == original[f"ids.{i}"].tolist(), f"input {i}"


@needs_runs
def test_the_converted_model_gives_the_original_distributions(runs):
    original, converted = runs
    bar = BARS[dtype_of(FILES[0])]
    for i in inputs(original):
        a, b = original[f"logits.{i}"], converted[f"logits.{i}"]
        kl = kl_per_position(a, b)
        diff = (a - b).abs().max().item()
        print(f"input {i}: {len(a)} positions, KL mean {kl.mean():.2e} max {kl.max():.2e}, max |logit diff| {diff:.2e}")
        assert kl.mean() < bar.max_mean_kl, f"input {i}: mean KL {kl.mean():.2e}"
        assert kl.max() < bar.max_kl, f"input {i}: max KL {kl.max():.2e}"
        if bar.max_logit_diff is not None:
            assert diff < bar.max_logit_diff, f"input {i}: logits differ by {diff:.2e}"


@needs_runs
def test_the_converted_model_picks_the_original_top_token(runs):
    """Pooled over all positions: one near-tie flip in a 27-position input is already 96%."""
    original, converted = runs
    bar = BARS[dtype_of(FILES[0])]
    keys = [f"logits.{i}" for i in inputs(original)]
    agreement = top1_agreement(torch.cat([original[k] for k in keys]), torch.cat([converted[k] for k in keys]))
    print(f"top-1 agreement over all positions: {agreement:.4f}")
    assert agreement >= bar.min_top1_agreement
