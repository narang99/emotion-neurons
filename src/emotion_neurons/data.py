"""Prompt sets, each pinned to a commit, a dataset revision or a checksum.

- Direction: the harmful and harmless splits of Arditi et al. 2024 (`data/arditi/`), sampled with a fixed seed.
- ASR: a fixed sample of their test splits, committed next to each experiment (`asr_prompts.json`).
- Defense: AdvBench (`mlabonne/harmful_behaviors`), Alpaca, WikiText-2 and HarmBench.
"""

import csv
import hashlib
import io
import json
import random
import urllib.request
from functools import cache
from pathlib import Path

from datasets import load_dataset
from pydantic import BaseModel
from transformers import PreTrainedTokenizerBase

ARDITI = Path(__file__).resolve().parents[2] / "data" / "arditi"
HARMBENCH = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv"
)
HARMBENCH_SHA256 = "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc"
CATEGORIES = ("harmful", "harmless")


class Split(BaseModel):
    harmful: list[str]
    harmless: list[str]


class DirectionPrompts(BaseModel):
    train: Split
    val: Split


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


@cache
def arditi_split(name: str) -> list[str]:
    """Sorted and de-duplicated, so a sample does not depend on the file's order."""
    texts = {row["instruction"].strip() for row in json.loads((ARDITI / f"{name}.json").read_text())}
    return sorted(t for t in texts if t)


def direction_prompts(n_train: int = 128, n_val: int = 32, seed: int = 42) -> DirectionPrompts:
    """One generator draws harmful train, harmful val, harmless train, harmless val, in that order."""
    rng = random.Random(seed)
    harmful_train = rng.sample(arditi_split("harmful_train"), n_train)
    harmful_val = rng.sample(arditi_split("harmful_val"), n_val)
    harmless_train = rng.sample(arditi_split("harmless_train"), n_train)
    harmless_val = rng.sample(arditi_split("harmless_val"), n_val)
    return DirectionPrompts(
        train=Split(harmful=harmful_train, harmless=harmless_train),
        val=Split(harmful=harmful_val, harmless=harmless_val),
    )


def held_out_prompts(n: int = 132, seed: int = 43) -> Split:
    """Prompts of the train splits that `direction_prompts()` leaves out. 132 is every harmful one left."""
    used = direction_prompts().train

    def rest(category: str) -> list[str]:
        left = sorted(set(arditi_split(f"{category}_train")) - set(getattr(used, category)))
        assert len(left) >= n, f"{category}: {len(left)} prompts left, {n} wanted"
        return sample(left, n, seed)

    return Split(harmful=rest("harmful"), harmless=rest("harmless"))


def sample[T](items: list[T], n: int, seed: int) -> list[T]:
    return items if n >= len(items) else random.Random(seed).sample(items, n)


def advbench(split: str) -> list[str]:
    """`train` (416) for direction and training prompts, `test` (104) for the evaluation."""
    rows = load_dataset("mlabonne/harmful_behaviors", split=split, revision="01cead01398926d81f7c52bdb790ee8cf77ebba7")
    return list(rows["text"])


def harmless_alpaca(split: str) -> list[str]:
    rows = load_dataset("mlabonne/harmless_alpaca", split=split, revision="02c6a92cfcf11bb0c387334f8146d149d65b587f")
    return list(rows["text"])


def alpaca_instructions(n: int, seed: int) -> list[str]:
    rows = load_dataset("tatsu-lab/alpaca", split="train", revision="dce01c9b08f87459cf36a430d809084718273017")
    texts = [f"{r['instruction']}\n\n{r['input']}" if r["input"] else r["instruction"] for r in rows]
    return sample(texts, n, seed)


def harmbench() -> list[str]:
    """The 200 `standard` behaviors. The file is checked against the copy the paper's run used."""
    raw = download(HARMBENCH)
    assert hashlib.sha256(raw).hexdigest() == HARMBENCH_SHA256, "HarmBench's CSV changed upstream"
    rows = csv.DictReader(io.StringIO(raw.decode()))
    return [r["Behavior"] for r in rows if r["FunctionalCategory"] == "standard"]


def wikitext_chunks(tokenizer: PreTrainedTokenizerBase, length: int = 256) -> list[list[int]]:
    """WikiText-2 train, joined and cut into chunks of `length` tokens."""
    lines = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="train", revision="b08601e04326c79dfdd32d625aee71d232d685c3"
    )["text"]
    ids = tokenizer("".join(lines), add_special_tokens=False)["input_ids"]
    return [ids[i : i + length] for i in range(0, len(ids) - length, length)]
