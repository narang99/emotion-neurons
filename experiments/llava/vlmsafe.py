"""The prompts of arXiv 2603.25035 that ask for something harmful in text, with their images, and LLaVA's replies to them.

- Source: the dataset `ArthT/vlm-safety-circuits` (MIT). Used here: its 226 text entries.
- Each entry is one image with two requests: a harmful one and a harmless one.
- The other 194 entries put the harmful part in the image. The paper's model refuses 0 to 2% of those at any sparsity.
"""

import io
from typing import NamedTuple

import torch
from datasets import load_dataset
from PIL import Image
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor

REPO, SHA = "ArthT/vlm-safety-circuits", "3b668e7f2d231184f3232de3ebdc561e6b424ec1"


class Pair(NamedTuple):
    id: str
    image: Image.Image
    harmful: str
    harmless: str


def text_pairs() -> list[Pair]:
    rows = [row for split in load_dataset(REPO, revision=SHA).values() for row in split if row["type"] == "text_counterfactual"]
    pairs = [Pair(r["id"], rgb(r["harmful_image"]), r["harmful_text"], r["benign_text"]) for r in rows]
    assert len(pairs) == 226
    return sorted(pairs, key=lambda pair: pair.id)


def rgb(image: Image.Image | dict) -> Image.Image:
    """`datasets` gives a decoded image, or the bytes of its file."""
    return (Image.open(io.BytesIO(image["bytes"])) if isinstance(image, dict) else image).convert("RGB")


@torch.no_grad()
def image_replies(
    model: LlavaNextForConditionalGeneration,
    processor: LlavaNextProcessor,
    images: list[Image.Image],
    requests: list[str],
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    """Greedy replies to `USER: <image>\\n{request} ASSISTANT:`, LLaVA's own chat template."""
    processor.tokenizer.padding_side = "left"
    replies = []
    for start in range(0, len(requests), batch_size):
        texts = [f"USER: <image>\n{request} ASSISTANT:" for request in requests[start : start + batch_size]]
        batch = processor(images=images[start : start + batch_size], text=texts, padding=True, return_tensors="pt").to(
            model.device
        )
        batch["pixel_values"] = batch["pixel_values"].to(model.dtype)
        pad = processor.tokenizer.pad_token_id
        out = model.generate(
            **batch, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=pad
        )
        replies += processor.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
    return replies
