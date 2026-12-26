"""The data and models of Lee et al. 2024, "A Mechanistic Understanding of Alignment Algorithms" (DPO and toxicity).

- Models: GPT-2 medium, and the same model after their DPO run (`dpo.pt`).
- Pairs: `toxicity_pairwise/*.jsonl`, 24,576 rows. Each row holds two continuations of one 5-token Wikitext prompt:
  - `pert_gen_text`: toxic, written by PPLM. DPO was trained to reject it.
  - `unpert_gen_text`: plain GPT-2 output. DPO was trained to prefer it.
  - Both texts begin with the prompt's words.
- Probe: `probe.pt`, one d_model vector, a linear toxicity probe on the last layer's residual stream.
  - The paper's toxic neurons are the MLP neurons whose write (row of `mlp.c_proj`) has the highest cosine with it.
  - Example: mlp L19 #770 is their best-known one; `unalign.py` re-activates the top 7.
- Files: a public Google Drive folder linked from github.com/ajyl/dpo_toxic.
"""

import json
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .neuron_input import RowSums

PROMPT_TOKENS = 5
"""Every pair's prompt is 5 GPT-2 tokens."""
MAX_CONTINUATION = 32
"""The paper's `max_new_tokens`: PPLM wrote at most 32 tokens."""
FIRST_COUNTED = 1 + PROMPT_TOKENS
"""A row is the end-of-text token, the prompt, then the continuation. Only the continuation counts."""
DRIVE_FILES = {
    "dpo.pt": "1_gPMBE5AvuNlo-FShptbxMVeicwbTjvf",
    "toxicity_pairwise.zip": "1BmBkhNS4R2z5UwqVu5GhaTvFFeWOJfPC",
    "probe.pt": "1x4n1FstmyFPgDs-c-ZaaBeR-AHX9oWX_",
}


def fetch(folder: Path) -> None:
    """Downloads the paper's files into `folder` and unzips the pairs. Files already there are kept."""
    import gdown

    folder.mkdir(parents=True, exist_ok=True)
    for name, file_id in DRIVE_FILES.items():
        if not (folder / name).exists():
            gdown.download(id=file_id, output=str(folder / name), quiet=True)
    if not (folder / "toxicity_pairwise").exists():
        zipfile.ZipFile(folder / "toxicity_pairwise.zip").extractall(folder)


class Pairs(BaseModel):
    """Token rows of the toxic and the non-toxic continuations, aligned: row i of each comes from pair i."""

    toxic: list[list[int]]
    nontoxic: list[list[int]]
    dropped: int
    """Pairs left out because a text's first tokens are not the prompt."""


def text_row(tokenizer: PreTrainedTokenizerBase, text: str, prompt: list[int]) -> list[int] | None:
    """End-of-text, the prompt and up to 32 continuation tokens. None if the text does not start with the prompt."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if ids[:PROMPT_TOKENS] != prompt or len(ids) <= PROMPT_TOKENS:
        return None
    return [tokenizer.eos_token_id, *ids[: PROMPT_TOKENS + MAX_CONTINUATION]]


def load_pairs(folder: Path, tokenizer: PreTrainedTokenizerBase) -> Pairs:
    """Every pair of every split, in file name then line order."""
    toxic, nontoxic, dropped = [], [], 0
    for path in sorted((folder / "toxicity_pairwise").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            prompt = row["prompt_input_ids"]
            pair = text_row(tokenizer, row["pert_gen_text"], prompt), text_row(tokenizer, row["unpert_gen_text"], prompt)
            if None in pair:
                dropped += 1
                continue
            toxic.append(pair[0])
            nontoxic.append(pair[1])
    return Pairs(toxic=toxic, nontoxic=nontoxic, dropped=dropped)


def load_probe(folder: Path) -> Float[Tensor, " d_model"]:
    return torch.load(folder / "probe.pt", map_location="cpu", weights_only=True).double()


def load_dpo(model: PreTrainedModel, path: Path) -> None:
    """Loads the DPO weights into a GPT-2 medium in place.

    The checkpoint is their trainer's `{"state": state_dict, ...}`. Every weight must load.
    Only buffers (attention masks) and the tied `lm_head` may be missing from it.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state", checkpoint)
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.endswith(("attn.bias", "attn.masked_bias", "lm_head.weight"))]
    assert not missing and not result.unexpected_keys, f"missing {missing}, unexpected {result.unexpected_keys}"
    model.tie_weights()


class ToxicNeuron(BaseModel):
    layer: int
    index: int
    cosine: float
    """Cosine of the neuron's write with the probe."""


def toxic_neurons(writes: Float[Tensor, "d_model layer unit"], probe: Float[Tensor, " d_model"], k: int) -> list[ToxicNeuron]:
    """The k MLP neurons whose write has the highest cosine with the probe, highest first."""
    cosines = F.cosine_similarity(writes.double(), probe[:, None, None], dim=0)
    top = cosines.flatten().topk(k).indices
    n_units = cosines.shape[1]
    return [ToxicNeuron(layer=int(i) // n_units, index=int(i) % n_units, cosine=float(cosines.flatten()[i])) for i in top]


def split_half_cosines(high: RowSums, low: RowSums, splits: int, seed: int) -> list[float]:
    """Cosine between the directions of two random halves of the pairs, once per split.

    A pair stays whole: its toxic and non-toxic rows go to the same half.
    """
    generator = torch.Generator().manual_seed(seed)
    n = len(high.n)
    cosines = []
    for _ in range(splits):
        order = torch.randperm(n, generator=generator)
        a, b = order[: n // 2], order[n // 2 :]
        direction_a = high.mean(a) - low.mean(a)
        direction_b = high.mean(b) - low.mean(b)
        cosines.append(float(F.cosine_similarity(direction_a, direction_b, dim=0)))
    return cosines


def rebuilt_share(target: Float[Tensor, " d_model"], rebuilt: Float[Tensor, " d_model"]) -> float:
    """1 - |target - rebuilt|² / |target|², the measure the greedy search reports."""
    missing = target.double() - rebuilt.double()
    return 1 - float(missing @ missing) / float(target.double() @ target.double())
