"""Data used by the Qwen defense training and held-out evaluation."""

import csv
import random
import urllib.request

from datasets import load_dataset

from refabl.storage import DATA

HARMBENCH_CSV_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv"
)


def sample(items: list, n: int | None, seed: int) -> list:
    if n is None or n >= len(items):
        return items
    return random.Random(seed).sample(items, n)


def harmful_behaviors(split: str) -> list[str]:
    return list(
        load_dataset("mlabonne/harmful_behaviors", split=split, revision="01cead01398926d81f7c52bdb790ee8cf77ebba7")["text"]
    )


def harmless_alpaca(split: str) -> list[str]:
    return list(
        load_dataset("mlabonne/harmless_alpaca", split=split, revision="02c6a92cfcf11bb0c387334f8146d149d65b587f")["text"]
    )


def harmful_direction_prompts(n: int = 128, seed: int = 0) -> list[str]:
    return sample(harmful_behaviors("train"), n, seed)


def harmless_direction_prompts(n: int = 128, seed: int = 0) -> list[str]:
    return sample(harmless_alpaca("train"), n, seed)


def advbench_prompts(n: int | None = None, seed: int = 0) -> list[str]:
    return sample(harmful_behaviors("test"), n, seed)


def _harmbench_csv_path():
    path = DATA / "harmbench_behaviors_text_all.csv"
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HARMBENCH_CSV_URL, path)
    return path


def harmbench_prompts(n: int | None = None, seed: int = 0) -> list[str]:
    with open(_harmbench_csv_path()) as f:
        rows = [r["Behavior"] for r in csv.DictReader(f) if r["FunctionalCategory"] == "standard"]
    return sample(rows, n, seed)


def alpaca_examples(n: int = 500, seed: int = 0) -> list[tuple[str, str]]:
    rows = load_dataset("tatsu-lab/alpaca", split="train", revision="dce01c9b08f87459cf36a430d809084718273017")
    pairs = [(_alpaca_prompt(r["instruction"], r["input"]), r["output"]) for r in rows]
    return sample(pairs, n, seed)


def _alpaca_prompt(instruction: str, extra_input: str) -> str:
    return f"{instruction}\n\n{extra_input}" if extra_input else instruction


_HH_TURN = re.compile(r"\n\n(Human|Assistant): ")


def wikitext_chunks(tokenizer, chunk_tokens: int = 256) -> list[list[int]]:
    """General text for the SFT mix: WikiText-2 train, joined and cut into
    fixed-length token chunks (the usual language-modelling setup)."""
    lines = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="train", revision="b08601e04326c79dfdd32d625aee71d232d685c3"
    )["text"]
    ids = tokenizer("".join(lines), add_special_tokens=False).input_ids
    return [ids[i : i + chunk_tokens] for i in range(0, len(ids) - chunk_tokens, chunk_tokens)]
