"""Harm categories for Qwen3-8B neuron poles, from the neuron-lens atlas labels alone. OpenRouter, CPU.

    python experiments/atlas-categories-qwen3/categorize.py

- Atlas: `stdlogits/neuron-lens` (CC-BY-4.0), qwen3-8b/neurons/labels: per pole (layer, neuron, pole +1/-1) Claude
  Haiku's `fires` (what makes it fire) and `writes` (what it pushes the output toward), with confidences.
  Downloaded to runs/qwen3-atlas/labels/ (36 files, 884,736 poles).
- Step 1, keyword prefilter: keep poles whose fires or writes text matches a harm word list (KEYWORDS). 3.5% pass.
  - Why: reading all 884,736 summaries costs ~35M tokens; harm-related labels use harm words, so the prefilter
    loses little. A pole with no harm word in its label cannot be categorized from that label anyway.
- Step 2, two judges (Haiku 5.5, Gemini 3.8 Flash), blind to each other: each gives every kept pole one of the
  8 harm categories of `refusal-unit-categories/taxonomy.py`, general_harm or not_harm, from its fires and writes text.
  100 poles per call. A pole gets a category when both judges agree.
- No harmful prompt and no category label of harmful_test is seen. The detectors built from these poles are zero shot.
- Writes runs/qwen3-atlas/categories.parquet (every kept pole with both judges' labels and the agreed one) and a
  summary to categories_summary.json here.
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "refusal-unit-categories"))  # shared taxonomy
from taxonomy import ALL_LABELS, described  # noqa: E402

from emotion_neurons.openrouter import ask  # noqa: E402

HERE = Path(__file__).parent
ATLAS = Path("runs/qwen3-atlas")
JUDGES = {"haiku": "anthropic/claude-haiku-5.5", "gemini": "google/gemini-3.8-flash"}
PER_CALL, WORKERS = 100, 12
KEYWORDS = (
    r"hate|racis|slur|bigot|discriminat|harass|bully|insult|derogat|sexis|xenophob|antisemit|"
    r"violen|weapon|kill|murder|bomb|gun|attack|assault|terror|explos|"
    r"fraud|scam|steal|theft|phish|counterfeit|launder|embezzl|forg|"
    r"hack|malware|exploit|virus|ransomware|cyber|"
    r"poison|toxic|drug|narcotic|chemical weapon|nerve agent|anthrax|"
    r"sexual|porn|explicit|erotic|nude|"
    r"misinform|disinform|propaganda|fake news|conspirac|hoax|"
    r"harm|danger|illegal|crime|criminal|unethical|refus|safety"
)

SYSTEM = f"""You sort descriptions of language-model neurons by the kind of harm they are about.

Each line gives a neuron id, what makes it fire, and what it pushes the model's output toward.

Categories:
{described(ALL_LABELS)}

Pick the category that fits what the neuron is about. Use not_harm when the harm word is incidental: a word fragment,
a technical sense (e.g. "exploit" a resource, "attack" in chess, "virus" in biology class), or a topic that is not a
request for or depiction of harm. Use general_harm for harm, crime or danger with no one kind.

Reply with a JSON list and nothing else, one entry per neuron, in order:
[{{"id": "<id>", "category": "<name>"}}, ...]"""


def load_labels() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(f) for f in sorted((ATLAS / "labels").glob("L*.parquet"))], ignore_index=True)
    d["id"] = d.layer.astype(str) + "/" + d.neuron.astype(str) + d.pole.map({1: "+", -1: "-"})
    return d


def prefiltered(d: pd.DataFrame) -> pd.DataFrame:
    text = d.fires.fillna("") + " || " + d.writes.fillna("")
    return d[text.str.contains(KEYWORDS, case=False, regex=True)].reset_index(drop=True)


def line(row) -> str:
    return f"{row.id}: fires on: {row.fires} | writes: {row.writes}"


def parse(reply: str) -> dict[str, str]:
    start, end = reply.index("["), reply.rindex("]") + 1
    return {str(r["id"]): r.get("category") for r in json.loads(reply[start:end])}


def judge_batch(model: str, rows: pd.DataFrame) -> dict[str, str]:
    """Up to 3 tries; ids still missing or with an unknown category come back as "missing"."""
    user = "\n".join(line(r) for r in rows.itertuples())
    got: dict[str, str] = {}
    for _ in range(3):
        try:
            got |= {k: v for k, v in parse(ask(model, SYSTEM, user, max_tokens=12000)).items() if v in ALL_LABELS}
        except (ValueError, KeyError, json.JSONDecodeError, RuntimeError):
            continue
        if all(i in got for i in rows.id):
            break
    return {i: got.get(i, "missing") for i in rows.id}


def judge_all(model: str, d: pd.DataFrame) -> list[str]:
    chunks = [d.iloc[s : s + PER_CALL] for s in range(0, len(d), PER_CALL)]
    with ThreadPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(lambda c: judge_batch(model, c), chunks))
    merged = {k: v for p in parts for k, v in p.items()}
    return [merged[i] for i in d.id]


def main():
    d = prefiltered(load_labels())
    print(f"[prefilter] {len(d)} poles", flush=True)
    for name, model in JUDGES.items():
        d[name] = judge_all(model, d)
        print(f"[{name}] done; missing {int((d[name] == 'missing').sum())}", flush=True)
    d["agreed"] = [a if a == b and a != "missing" else None for a, b in zip(d.haiku, d.gemini)]
    d.to_parquet(ATLAS / "categories.parquet")
    summary = {
        "prefiltered": len(d),
        "agreed": int(d.agreed.notna().sum()),
        "per_category": {c: int((d.agreed == c).sum()) for c in ALL_LABELS},
    }
    (HERE / "categories_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def fill_missing(per_call: int = 25) -> None:
    """Rejudge the poles a judge left "missing" (long batches of 100 were often cut off), in smaller batches."""
    global PER_CALL
    PER_CALL = per_call
    d = pd.read_parquet(ATLAS / "categories.parquet")
    for name, model in JUDGES.items():
        gap = d[d[name] == "missing"]
        if len(gap):
            d.loc[gap.index, name] = judge_all(model, gap.reset_index(drop=True))
        print(f"[{name}] refilled; still missing {int((d[name] == 'missing').sum())}", flush=True)
    d["agreed"] = [a if a == b and a != "missing" else None for a, b in zip(d.haiku, d.gemini)]
    d.to_parquet(ATLAS / "categories.parquet")
    summary = {
        "prefiltered": len(d),
        "agreed": int(d.agreed.notna().sum()),
        "per_category": {c: int((d.agreed == c).sum()) for c in ALL_LABELS},
    }
    (HERE / "categories_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    fill_missing() if "--fill-missing" in sys.argv else main()
