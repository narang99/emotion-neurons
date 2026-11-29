"""Qwen-7B-Chat converted to Qwen2 against Qwen-1's own 2023 code, on the full model. CPU, from saved logits.

- The logits come from two GPU runs (tests/integration/qwen1/README.md):
  - original.py, in an old-transformers environment;
  - converted.py, in the project environment, on the same token ids.
- Skipped unless both files are in $QWEN1_LOAD_DIR (default runs/qwen1_load).
- Checks, per input:
  - our tokenizer and chat format give Qwen-1's own token ids;
  - the next-token distributions match: KL(original || converted) and the top-1 token;
  - the logits match within fp32 noise. The two sides use different attention kernels, so not bit for bit.
"""

import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

RUN = Path(os.environ.get("QWEN1_LOAD_DIR", "runs/qwen1_load"))
MAX_KL = 1e-5
MAX_LOGIT_DIFF = 1e-2

pytestmark = pytest.mark.skipif(
    not (RUN / "original.safetensors").exists() or not (RUN / "converted.safetensors").exists(),
    reason=f"no saved logits in {RUN}: run tests/integration/qwen1/original.py and converted.py on a GPU",
)


@pytest.fixture(scope="module")
def runs() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    return load_file(str(RUN / "original.safetensors")), load_file(str(RUN / "converted.safetensors"))


def inputs(original: dict[str, torch.Tensor]) -> list[int]:
    return sorted(int(k.split(".")[1]) for k in original if k.startswith("ids."))


def kl_per_position(original: torch.Tensor, converted: torch.Tensor) -> torch.Tensor:
    """KL(original || converted) of the next-token distributions, in fp64, one value per position."""
    p, q = original.double().log_softmax(-1), converted.double().log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1)


def test_our_tokenizer_and_chat_format_give_qwen1s_own_ids(runs):
    original, converted = runs
    for i in inputs(original):
        assert converted[f"ids.{i}"].tolist() == original[f"ids.{i}"].tolist(), f"input {i}"


def test_the_converted_model_gives_the_original_distributions(runs):
    original, converted = runs
    for i in inputs(original):
        a, b = original[f"logits.{i}"], converted[f"logits.{i}"]
        kl = kl_per_position(a, b)
        diff = (a - b).abs().max().item()
        print(f"input {i}: {len(a)} positions, max KL {kl.max():.2e}, max |logit diff| {diff:.2e}")
        assert torch.equal(a.argmax(-1), b.argmax(-1)), f"input {i}: top-1 token differs"
        assert kl.max() < MAX_KL, f"input {i}: KL {kl.max():.2e}"
        assert diff < MAX_LOGIT_DIFF, f"input {i}: logits differ by {diff:.2e}"
