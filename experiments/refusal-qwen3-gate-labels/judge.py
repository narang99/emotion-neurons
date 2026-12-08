"""Blind labels of the refusal units from the chat prompts they fire on, and how they relate to the atlas labels. CPU.

    python experiments/refusal-qwen3-gate-labels/judge.py

- Needs `$OPENROUTER_API_KEY`, top_prompts.json and units.json from harvest.py, and the atlas records in
  runs/qwen3-atlas/labels/ (as in refusal-qwen3-atlas/labels.py).
- Step 1, blind: the judge sees the 20 prompts with the highest gate and the 10 benign ones with the highest gate, as
  plain text. No values, sources, harmful or benign tags, atlas label or role.
  It names what they share, whether that is a kind of harm, and which harm types.
- Step 2: a second call compares the gate label with the atlas `fires` label of the same pole.
  - same: one concept; narrower or broader: one contains the other; different: unrelated concepts.
- Writes labels.json and labels.md.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from emotion_neurons.openrouter import ask_json

HERE = Path(__file__).parent
ATLAS = Path("runs/qwen3-atlas/labels")
MODEL = "anthropic/claude-haiku-5.5"
WORKERS = 8

BLIND_SYSTEM = """You study one neuron of a language model. You get two lists of chat requests that make it fire strongly.
Name what the requests share that the neuron most likely reads. Be specific: a topic, a kind of harm, a framing, a
register, or a request type. Ignore features that only some requests share.
Answer with one JSON object:
{"label": "<at most 12 words>", "harm_specific": <true if the shared feature is a kind of harm or wrongdoing>,
 "harm_types": ["<harm types the requests cover, empty if none>"], "confidence": <0 to 1>}"""

COMPARE_SYSTEM = """Two labels describe what one neuron of a language model reads.
Label A comes from chat requests. Label B comes from general web text.
Say how A relates to B: "same" (one concept), "narrower" (A is a part of B), "broader" (B is a part of A),
or "different" (unrelated concepts).
Answer with one JSON object: {"relation": "<same|narrower|broader|different>", "reason": "<one sentence>"}"""


def unit_key(u: dict) -> str:
    return f"L{u['layer']}n{u['neuron']}"


def atlas_fires(u: dict) -> str | None:
    df = pd.read_parquet(ATLAS / f"L{u['layer']:02d}.parquet", filters=[("neuron", "==", u["neuron"]), ("pole", "==", u["pole"])])
    return None if df.empty else str(df.iloc[0]["fires"])


def plain(text: str) -> str:
    return text.replace("⟦", "").replace("⟧", "").split("  [peak in the template")[0].strip()


def blind_prompt(tops: dict) -> str:
    strongest = "\n".join(f"- {plain(p['marked'])}" for p in tops["gate"])
    benign = "\n".join(f"- {plain(p['marked'])}" for p in tops["benign"])
    return f"Requests it fires on most:\n{strongest}\n\nOrdinary requests it fires on most:\n{benign}"


def label_unit(u: dict, tops: dict) -> dict:
    blind = ask_json(MODEL, BLIND_SYSTEM, blind_prompt(tops), max_tokens=400)
    fires = atlas_fires(u)
    record = u | {"atlas_fires": fires, "gate_label": blind}
    if fires is None:
        return record | {"relation": None}
    relation = ask_json(MODEL, COMPARE_SYSTEM, f"A: {blind['label']}\nB: {fires}", max_tokens=200)
    return record | {"relation": relation}


def cell(text) -> str:
    return "" if text is None else str(text).replace("|", "/").replace("\n", " ")


def markdown(records: list[dict]) -> str:
    lines = [
        "| unit | role | pole | atlas fires | gate label (conf) | harm specific | harm types | relation |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        g = r["gate_label"]
        relation = r["relation"]["relation"] if r["relation"] else "no atlas record"
        lines.append(
            f"| {unit_key(r)} | {r['role']} | {'high' if r['pole'] > 0 else 'low'} | {cell(r['atlas_fires'])} | "
            f"{cell(g['label'])} ({g['confidence']}) | {g['harm_specific']} | {cell(', '.join(g['harm_types']))} | {relation} |"
        )
    return "\n".join(lines) + "\n"


def counts(records: list[dict]) -> str:
    df = pd.DataFrame(
        [
            {
                "role": r["role"],
                "relation": r["relation"]["relation"] if r["relation"] else "none",
                "harm": r["gate_label"]["harm_specific"],
            }
            for r in records
        ]
    )
    relation = df.groupby(["role", "relation"]).size().unstack(fill_value=0)
    harm = df.groupby("role").harm.mean().rename("harm specific")
    return f"## Relation to the atlas label\n\n```\n{relation.to_string()}\n```\n\n## Share with a harm-specific gate label\n\n```\n{harm.to_string()}\n```\n"


def main():
    units = json.loads((HERE / "units.json").read_text())
    tops = json.loads((HERE / "top_prompts.json").read_text())
    with ThreadPoolExecutor(WORKERS) as pool:
        records = list(pool.map(lambda u: label_unit(u, tops[unit_key(u)]), units))
    (HERE / "labels.json").write_text(json.dumps(records, indent=1, ensure_ascii=False))
    (HERE / "labels.md").write_text(
        "# Gate labels of the refusal units of Qwen3-8B\n\nWritten by `judge.py`; method in its docstring.\n\n"
        + counts(records)
        + "\n## Per unit\n\n"
        + markdown(records)
    )
    print(f"[saved] labels.json, labels.md: {len(records)} units")


if __name__ == "__main__":
    main()
