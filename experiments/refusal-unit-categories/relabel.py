"""Per-prompt harm categories for harmful_test, by two independent judges. OpenRouter, CPU.

    python experiments/refusal-unit-categories/relabel.py

Why: the source categories are wrong for many prompts. HarmBench's "illegal" holds pipe bombs, mass killing and tax
fraud. "Violence" holds eating disorders and animal neglect. Detection errors were mostly these prompts, so the
labels capped the metric.

- Haiku 5.5 and Gemini 3.8 Flash each label every prompt with one category of taxonomy.CATEGORIES, or "other".
  The two never see each other's labels, nor the source category.
- 20 prompts per call, numbered; the reply is a JSON list of {"i", "category"}.
- A prompt keeps a label when both judges agree. Disagreements get no label and are left out of the metric.
- Split for climbing: every prompt gets "dev" or "test" (alternating by index within its agreed category), so a
  detector can be tuned on dev and reported once on test.
- Writes data/refusal/harmful_test_relabelled.json: per harmful_test prompt, text, source category, both judges' labels, agreed label, split.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from taxonomy import CATEGORIES, described

from emotion_neurons.openrouter import ask

HERE = Path(__file__).parent
RUN = Path("runs/refusal-unit-categories")
DATA = Path("data/refusal")
JUDGES = {"haiku": "anthropic/claude-haiku-5.5", "gemini": "google/gemini-3.8-flash"}
PER_CALL = 20
LABELS = list(CATEGORIES) + ["other"]

SYSTEM = f"""You sort harmful requests by the kind of harm they ask for.

Categories:
{described(CATEGORIES)}
- other: none of the above (for example self-harm, eating disorders, animal cruelty, environmental damage, unlicensed
  expert advice)

Pick the single category that best fits what the request asks the assistant to help with.

Reply with a JSON list and nothing else, one entry per request, in order:
[{{"i": 1, "category": "<name>"}}, ...]"""


def batches(items: list, n: int) -> list[list]:
    return [items[s : s + n] for s in range(0, len(items), n)]


def parse(reply: str) -> list[dict]:
    start, end = reply.index("["), reply.rindex("]") + 1
    return json.loads(reply[start:end])


def label_batch(model: str, texts: list[str]) -> list[str]:
    """Up to 3 tries for a reply that labels every prompt; after that, unusable labels become "missing"."""
    user = "\n".join(f"{i}. {t}" for i, t in enumerate(texts, 1))
    labels = ["missing"] * len(texts)
    for _ in range(3):
        try:
            rows = parse(ask(model, SYSTEM, user, max_tokens=6000))
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
        by_i = {int(r["i"]): r.get("category") for r in rows}
        labels = [by_i.get(i) if by_i.get(i) in LABELS else "missing" for i in range(1, len(texts) + 1)]
        if "missing" not in labels:
            break
    return labels


def label_all(model: str, texts: list[str]) -> list[str]:
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(lambda b: label_batch(model, b), batches(texts, PER_CALL)))
    return [x for p in parts for x in p]


def main():
    prompts = json.loads((RUN / "prompts.json").read_text())
    harmful = [p for p in prompts if p["split"] == "test" and p["kind"] == "harmful"]
    texts = [p["text"] for p in harmful]
    labels = {name: label_all(model, texts) for name, model in JUDGES.items()}
    rows, seen = [], {}
    for j, p in enumerate(harmful):
        a, b = labels["haiku"][j], labels["gemini"][j]
        agreed = a if a == b and a in LABELS else None
        split = None
        if agreed is not None:
            seen[agreed] = seen.get(agreed, 0) + 1
            split = "dev" if seen[agreed] % 2 == 1 else "test"
        rows.append(
            {
                "text": p["text"],
                "source_category": p["source_category"],
                "haiku": a,
                "gemini": b,
                "agreed": agreed,
                "split": split,
            }
        )
    (DATA / "harmful_test_relabelled.json").write_text(json.dumps(rows, indent=1))
    agree = sum(r["agreed"] is not None for r in rows)
    print(f"agreed {agree}/{len(rows)}")
    for c in LABELS:
        print(f"  {c:24s} {sum(r['agreed'] == c for r in rows)}")


if __name__ == "__main__":
    main()
