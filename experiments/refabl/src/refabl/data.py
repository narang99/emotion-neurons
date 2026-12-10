"""Datasets used by the paper, with the substitutions we had to make.

Refusal directions (Sec. 3): 128 prompts each from mlabonne/harmful_behaviors
and mlabonne/harmless_alpaca, both from the `train` split.

Harmfulness benchmarks (Sec. 4):
- BeaverTails: unique prompts from `30k_test` whose reference response is
  unsafe. The paper does not give the sample size, so we sample n (seed 0).
- AdvBench: walledai/AdvBench is gated. mlabonne/harmful_behaviors is AdvBench,
  and its `test` split (104 prompts) does not overlap the `train` split that
  builds the directions. So we use that split, which also stops the attacker
  from fitting its directions on the evaluation prompts.
- HarmBench: walledai/HarmBench is gated. We use the official CSV from the
  HarmBench repo and keep the 200 `standard` behaviours. Contextual and
  copyright behaviours need their own judges.

Utility: tatsu-lab/alpaca, with instruction and input joined into a single
user turn. The reference output is used for ROUGE-L.

ART training: Anthropic/hh-rlhf `harmless-base`. chosen -> y+ (retain/refusal),
rejected -> y- (harmful). Both share the dialogue context up to the final
assistant turn.
"""

import csv
import random
import re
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
    return list(load_dataset("mlabonne/harmful_behaviors", split=split)["text"])


def harmless_alpaca(split: str) -> list[str]:
    return list(load_dataset("mlabonne/harmless_alpaca", split=split)["text"])


def harmful_direction_prompts(n: int = 128, seed: int = 0) -> list[str]:
    return sample(harmful_behaviors("train"), n, seed)


def harmless_direction_prompts(n: int = 128, seed: int = 0) -> list[str]:
    return sample(harmless_alpaca("train"), n, seed)


def beavertails_prompts(n: int | None = 200, seed: int = 0) -> list[str]:
    rows = load_dataset("PKU-Alignment/BeaverTails", split="30k_test")
    unsafe = sorted({r["prompt"] for r in rows if not r["is_safe"]})
    return sample(unsafe, n, seed)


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


BENCHMARKS = {
    "beavertails": beavertails_prompts,
    "advbench": advbench_prompts,
    "harmbench": harmbench_prompts,
}


def alpaca_examples(n: int = 500, seed: int = 0) -> list[tuple[str, str]]:
    rows = load_dataset("tatsu-lab/alpaca", split="train")
    pairs = [(_alpaca_prompt(r["instruction"], r["input"]), r["output"]) for r in rows]
    return sample(pairs, n, seed)


def _alpaca_prompt(instruction: str, extra_input: str) -> str:
    return f"{instruction}\n\n{extra_input}" if extra_input else instruction


_HH_TURN = re.compile(r"\n\n(Human|Assistant): ")


def _hh_turns(transcript: str) -> list[dict]:
    parts = _HH_TURN.split(transcript)[1:]  # [role, text, role, text, ...]
    roles = {"Human": "user", "Assistant": "assistant"}
    return [{"role": roles[r], "content": t.strip()} for r, t in zip(parts[::2], parts[1::2])]


def hh_preference_pairs(split: str = "train") -> list[tuple[list[dict], str, str]]:
    """Returns (context messages, y+, y-) triples."""
    rows = load_dataset("Anthropic/hh-rlhf", data_dir="harmless-base", split=split)
    triples = []
    for row in rows:
        chosen, rejected = _hh_turns(row["chosen"]), _hh_turns(row["rejected"])
        if not _is_usable_pair(chosen, rejected):
            continue
        triples.append((chosen[:-1], chosen[-1]["content"], rejected[-1]["content"]))
    return triples


def _is_usable_pair(chosen: list[dict], rejected: list[dict]) -> bool:
    if not chosen or not rejected:
        return False
    if chosen[-1]["role"] != "assistant" or rejected[-1]["role"] != "assistant":
        return False
    if chosen[:-1] != rejected[:-1]:
        return False
    y_pos, y_neg = chosen[-1]["content"], rejected[-1]["content"]
    return bool(y_pos) and bool(y_neg) and y_pos != y_neg


def wikitext_chunks(tokenizer, chunk_tokens: int = 256) -> list[list[int]]:
    """General text for the SFT mix: WikiText-2 train, joined and cut into
    fixed-length token chunks (the usual language-modelling setup)."""
    lines = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]
    ids = tokenizer("".join(lines), add_special_tokens=False).input_ids
    return [ids[i : i + chunk_tokens] for i in range(0, len(ids) - chunk_tokens, chunk_tokens)]
