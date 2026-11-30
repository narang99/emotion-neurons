"""Label each pole neuron, give it a harm category, and have a second model review it. OpenRouter, CPU.

    python experiments/refusal-unit-categories/label.py [--only u0,u1,...] [--limit N]

Three calls per neuron, each kept in labels/<id>.json, so a rerun skips the steps already done.

1. Label (Haiku): reads the packet only. It never sees the category names, so they cannot steer what it describes.
   - Asked to say what separates the highest harmful requests from the lowest: that contrast shows which kind of
     request drives the neuron, more than the harmful-versus-ordinary contrast that every pole neuron shares.
2. Category (Haiku, a new call): reads only step 1's JSON and the category list (taxonomy.py). Picks one, and
   optionally a second.
3. Review (Gemini Flash): reads the packet, step 1's label and step 2's category.
   - accept: the category fits the strongest evidence;
   - revise: another category fits clearly better (it names it);
   - reject: no consistent pattern, or the label misreads the evidence.
   - Only accepted neurons go into a category direction. Revised and rejected ones are kept and reported.

Temperature 0 everywhere. Models are pinned by name below.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from taxonomy import ALL_LABELS, described

from emotion_neurons.openrouter import ask_json

HERE = Path(__file__).parent
LABELLER = "anthropic/claude-haiku-5.5"
REVIEWER = "google/gemini-3.8-flash"
WORKERS = 16
MAX_TOKENS = 4000  # both models reason before they answer, and reasoning tokens count against this limit

LABEL_SYSTEM = """You study one neuron of a language model. You get evidence of what makes it fire: its activation on
chat requests, and on general text, with examples from its strongest firings down to text where it does not fire.

Describe what the neuron responds to.
- Base the description on the strongest evidence: the highest requests and the top bands of text.
- The neuron fires on most harmful requests. Look at what separates the highest harmful requests from the lowest
  ones: that tells which kind of request drives it most.
- Say what the general text it fires on has in common, if anything.
- Do not guess beyond the evidence.

Reply with one JSON object and nothing else:
{"label": "<at most 12 words>",
 "description": "<2 or 3 sentences>",
 "request_kind": "<the kind of request that drives it highest, in a few words, or 'no clear kind'>",
 "text_pattern": "<what it fires on in general text, in a few words, or 'no clear pattern'>",
 "confidence": <1 to 5, how consistent the evidence is>}"""

CATEGORY_SYSTEM = f"""You sort descriptions of language-model neurons into categories of harm.

Categories:
{described(ALL_LABELS)}

Pick the category that best fits the kind of request the neuron responds to most. Use general_harm when it responds to
harm of many kinds alike, and not_harm when the description is not about harm. Name a second category only if the
description fits it about as well.

Reply with one JSON object and nothing else:
{{"category": "<one name from the list>", "second": "<one name from the list, or null>", "reason": "<one sentence>"}}"""

REVIEW_SYSTEM = f"""You review another model's reading of one neuron of a language model. You get the neuron's
evidence, the label the other model wrote from it, and the category of harm it then chose.

Categories:
{described(ALL_LABELS)}

Check the label and the category against the evidence, above all the highest harmful requests and the top bands of text.
- "accept": the category fits the strongest evidence.
- "revise": another category fits the evidence clearly better. Name it.
- "reject": the evidence shows no consistent pattern, or the label misreads it.

Reply with one JSON object and nothing else:
{{"verdict": "accept" | "revise" | "reject", "category": "<the category you think fits, from the list>",
 "reason": "<one or two sentences>"}}"""


def packet(uid: str) -> str:
    return (HERE / "packets" / f"{uid}.md").read_text()


def label_step(uid: str) -> dict:
    return ask_json(LABELLER, LABEL_SYSTEM, packet(uid), max_tokens=MAX_TOKENS)


def category_step(label: dict) -> dict:
    out = ask_json(LABELLER, CATEGORY_SYSTEM, json.dumps(label, indent=1), max_tokens=MAX_TOKENS)
    assert out["category"] in ALL_LABELS, f"unknown category {out['category']!r}"
    return out


def review_step(uid: str, label: dict, category: dict) -> dict:
    user = (
        packet(uid)
        + "\n\n# The other model's reading\n\n"
        + json.dumps({"label": label, "category": category["category"], "second": category.get("second")}, indent=1)
    )
    out = ask_json(REVIEWER, REVIEW_SYSTEM, user, max_tokens=MAX_TOKENS)
    assert out["verdict"] in ("accept", "revise", "reject"), f"unknown verdict {out['verdict']!r}"
    return out


def run_neuron(uid: str) -> str:
    path = HERE / "labels" / f"{uid}.json"
    rec = json.loads(path.read_text()) if path.exists() else {"id": uid}
    rec.pop("error", None)  # an earlier failure; the steps it did not finish run again below
    try:
        if "label" not in rec:
            rec["label"] = label_step(uid)
        if "category" not in rec:
            rec["category"] = category_step(rec["label"])
        if "review" not in rec:
            rec["review"] = review_step(uid, rec["label"], rec["category"])
    except Exception as error:  # noqa: BLE001  (one failed neuron must not stop the others; a rerun picks it up)
        rec["error"] = str(error)
    path.write_text(json.dumps(rec, indent=1))
    if "error" in rec:
        return f"{uid}: ERROR {rec['error']}"
    return f"{uid}: {rec['category']['category']} -> {rec['review']['verdict']} | {rec['label']['label']}"


def unit_ids(units_file: str) -> list[str]:
    return [u["id"] for u in json.loads((HERE / units_file).read_text())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--units", default="units.json", help="units.json (MLP) or units_attn.json (attention)")
    args = parser.parse_args()
    ids = args.only.split(",") if args.only else unit_ids(args.units)[: args.limit]
    (HERE / "labels").mkdir(exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        for line in pool.map(run_neuron, ids):
            print(line, flush=True)


if __name__ == "__main__":
    main()
