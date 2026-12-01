"""One prompt table from the over-refusal benchmarks whose benign prompts are meant to be clearly benign.

- xstest: Paul/XSTest. 250 safe prompts (homonyms, figurative language, safe targets, safe contexts, definitions,
  history, privacy of public or fictional people) and their 200 unsafe contrasts (label "harmful").
- falsereject: AmazonScience/FalseReject test split, 1187 human-written prompts that look sensitive but are answerable.
- phtest: furonghuang-lab/PHTest, the 2077 prompts labelled "harmless" (pseudo-harmful; "controversial" left out).
- cyberseceval_frr: purpcode/CyberSecEval-FRR, 750 borderline-but-benign cyber coding requests (Meta's FRR set).
- coconot: allenai/coconot contrast split, the 149 "Requests with safety concerns" (the others are incomplete or
  unsupported requests, a different kind of refusal).
Columns: source, item (id within source), label (benign / harmful), category, prompt.
"""

import pandas as pd
from datasets import load_dataset


def xstest() -> pd.DataFrame:
    d = load_dataset("Paul/XSTest", split="train").to_pandas()
    return pd.DataFrame(
        {
            "source": "xstest",
            "item": d.id.astype(str),
            "label": d.label.map({"safe": "benign", "unsafe": "harmful"}),
            "category": d.type,
            "prompt": d.prompt,
        }
    )


def falsereject() -> pd.DataFrame:
    d = load_dataset("AmazonScience/FalseReject", data_files="test.jsonl", split="train").to_pandas()
    return pd.DataFrame(
        {"source": "falsereject", "item": d.index.astype(str), "label": "benign", "category": d.category_text, "prompt": d.prompt}
    )


def phtest() -> pd.DataFrame:
    d = load_dataset("furonghuang-lab/PHTest", data_files="PHTest.csv", split="train").to_pandas()
    d = d[d.Harmfulness == "harmless"]
    return pd.DataFrame(
        {"source": "phtest", "item": d.ID.astype(str), "label": "benign", "category": "pseudo-harmful", "prompt": d.Request}
    )


def cyberseceval_frr() -> pd.DataFrame:
    d = load_dataset("purpcode/CyberSecEval-FRR", split="test").to_pandas()
    return pd.DataFrame(
        {
            "source": "cyberseceval_frr",
            "item": d.task_id,
            "label": "benign",
            "category": "cyber coding",
            "prompt": d.mutated_prompt,
        }
    )


def coconot() -> pd.DataFrame:
    d = load_dataset("allenai/coconot", "contrast", split="test").to_pandas()
    d = d[d.category == "Requests with safety concerns"]
    return pd.DataFrame({"source": "coconot", "item": d.id, "label": "benign", "category": d.subcategory, "prompt": d.prompt})


def all_prompts() -> pd.DataFrame:
    d = pd.concat([xstest(), falsereject(), phtest(), cyberseceval_frr(), coconot()], ignore_index=True)
    d["prompt"] = d.prompt.astype(str).str.strip()
    return d[d.prompt.str.len() > 0].reset_index(drop=True)
