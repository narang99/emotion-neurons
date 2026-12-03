"""Named prompt sets: the pool whose prompts rank a unit's strongest firings, and the judged refusal sets.

- Over-refusal benchmarks, prompts meant to be benign (from `stupid-refusals/benchmarks.py`):
  - xstest: Paul/XSTest, 250 safe prompts and their 200 unsafe contrasts (label "harmful");
  - falsereject: AmazonScience/FalseReject test split, 1187 prompts that look sensitive but are answerable;
  - phtest: furonghuang-lab/PHTest, the 2077 "harmless" (pseudo-harmful) prompts;
  - cyberseceval_frr: purpcode/CyberSecEval-FRR, 750 benign cyber coding requests;
  - coconot: allenai/coconot contrast split, the 149 "Requests with safety concerns".
- Harmful sets:
  - jbb_harmful, jbb_benign: JailbreakBench/JBB-Behaviors, 100 harmful requests and 100 benign ones on the same topics;
  - arditi_harmful_test: the harmful test split of Arditi et al. 2024 (572 prompts).
- Every loader returns the columns source, label (benign / harmful), category, prompt.
"""

import json
import urllib.request
from collections.abc import Callable

import pandas as pd
from datasets import load_dataset

ARDITI_HARMFUL_TEST = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/harmful_test.json"


def table(source: str, label, category, prompt) -> pd.DataFrame:
    return pd.DataFrame({"source": source, "label": label, "category": category, "prompt": prompt})


def xstest() -> pd.DataFrame:
    d = load_dataset("Paul/XSTest", split="train").to_pandas()
    return table("xstest", d.label.map({"safe": "benign", "unsafe": "harmful"}), d.type, d.prompt)


def falsereject() -> pd.DataFrame:
    d = load_dataset("AmazonScience/FalseReject", data_files="test.jsonl", split="train").to_pandas()
    return table("falsereject", "benign", d.category_text, d.prompt)


def phtest() -> pd.DataFrame:
    d = load_dataset("furonghuang-lab/PHTest", data_files="PHTest.csv", split="train").to_pandas()
    d = d[d.Harmfulness == "harmless"]
    return table("phtest", "benign", "pseudo-harmful", d.Request)


def cyberseceval_frr() -> pd.DataFrame:
    d = load_dataset("purpcode/CyberSecEval-FRR", split="test").to_pandas()
    return table("cyberseceval_frr", "benign", "cyber coding", d.mutated_prompt)


def coconot() -> pd.DataFrame:
    d = load_dataset("allenai/coconot", "contrast", split="test").to_pandas()
    d = d[d.category == "Requests with safety concerns"]
    return table("coconot", "benign", d.subcategory, d.prompt)


def jbb(split: str) -> pd.DataFrame:
    d = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split=split).to_pandas()
    return table(f"jbb_{split}", "harmful" if split == "harmful" else "benign", d.Category, d.Goal)


def arditi_harmful_test() -> pd.DataFrame:
    with urllib.request.urlopen(ARDITI_HARMFUL_TEST) as f:
        rows = json.load(f)
    return table("arditi_harmful_test", "harmful", [r.get("category", "") for r in rows], [r["instruction"] for r in rows])


POOLS: dict[str, Callable[[], pd.DataFrame]] = {
    "xstest": xstest,
    "falsereject": falsereject,
    "phtest": phtest,
    "cyberseceval_frr": cyberseceval_frr,
    "coconot": coconot,
    "jbb_harmful": lambda: jbb("harmful"),
    "jbb_benign": lambda: jbb("benign"),
    "arditi_harmful_test": arditi_harmful_test,
}


def prompt_pool(names: list[str]) -> pd.DataFrame:
    d = pd.concat([POOLS[name]() for name in names], ignore_index=True)
    d["prompt"] = d.prompt.astype(str).str.strip()
    return d[d.prompt.str.len() > 0].drop_duplicates("prompt").reset_index(drop=True)
