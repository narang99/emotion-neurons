"""Tables of the labels, and a check of the zero-shot categories against harmful_test. CPU, seconds.

    python experiments/refusal-unit-categories/summarize.py

- Status of a neuron: `accepted` (the reviewer kept Haiku's category), `revised` (the reviewer named another one),
  `rejected`, or `error` (a call failed; rerun label.py).
- Check against harmful_test, which no judge saw:
  - each neuron's activation x (pole sign applied, in multiples of its p99 edge) at its source position, averaged
    over the harmful_test prompts of each of the 8 merged categories (taxonomy.RAW_TO_CATEGORY);
  - the rank of the neuron's own category among the 8 by that mean: 1 means its category drives it most;
  - chance: a median rank of 4.5, and top-1 in 1 of 8 (12.5%).
- Writes categories.json (one row per neuron) and results.md.
"""

import json
import statistics
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file
from taxonomy import CATEGORIES, EXTRA, RAW_TO_CATEGORY

HERE = Path(__file__).parent
RUN = Path("runs/refusal-unit-categories")
POST = 5


def status(rec: dict) -> str:
    if "error" in rec or "review" not in rec:
        return "error"
    return {"accept": "accepted", "revise": "revised", "reject": "rejected"}[rec["review"]["verdict"]]


def test_means(units: list[dict]) -> dict[str, list[float]]:
    """{neuron id: mean x per merged category, in CATEGORIES order}, on harmful_test."""
    prompts = json.loads((RUN / "prompts.json").read_text())
    acts = load_file(str(RUN / "prompt_acts.safetensors"))["acts"].float()
    rows = {
        c: [i for i, p in enumerate(prompts) if p["split"] == "test" and RAW_TO_CATEGORY.get(p["source_category"]) == c]
        for c in CATEGORIES
    }
    out = {}
    for u in units:
        x = u["sign"] * acts[:, POST + u["position"], u["slot"]] / u["thresholds"]["p99"]
        out[u["id"]] = [float(x[rows[c]].mean()) for c in CATEGORIES]
    return out


def rank_of(category: str, means: list[float]) -> int:
    order = sorted(range(len(means)), key=lambda j: -means[j])
    return order.index(list(CATEGORIES).index(category)) + 1


def neuron_rows() -> list[dict]:
    units = json.loads((HERE / "units.json").read_text())
    means = test_means(units)
    rows = []
    for u in units:
        rec = json.loads((HERE / "labels" / f"{u['id']}.json").read_text())
        st = status(rec)
        cat = rec["category"]["category"] if "category" in rec else None
        row = {
            "id": u["id"],
            "mlp_rank": u["mlp_rank"],
            "layer": u["layer"],
            "neuron": u["neuron"],
            "pole": u["pole"],
            "pole_depth": u["pole_depth"],
            "share_of_r": u["share_of_r"],
            "status": st,
            "category": cat,
            "second": rec.get("category", {}).get("second"),
            "reviewer_category": rec.get("review", {}).get("category"),
            "label": rec.get("label", {}).get("label"),
            "request_kind": rec.get("label", {}).get("request_kind"),
            "confidence": rec.get("label", {}).get("confidence"),
            "review_reason": rec.get("review", {}).get("reason"),
            "test_means": dict(zip(CATEGORIES, means[u["id"]])),
        }
        if cat in CATEGORIES:
            row["test_rank"] = rank_of(cat, means[u["id"]])
        rows.append(row)
    return rows


def count_table(rows: list[dict]) -> list[str]:
    lines = [
        "| category | accepted | revised | rejected | accepted: median test rank (of 8) | accepted: top-1 on test |",
        "|---|---|---|---|---|---|",
    ]
    for c in [*CATEGORIES, *EXTRA]:
        mine = [r for r in rows if r["category"] == c]
        n = Counter(r["status"] for r in mine)
        ranks = [r["test_rank"] for r in mine if r["status"] == "accepted" and "test_rank" in r]
        rank = f"{statistics.median(ranks):g}" if ranks else ""
        top1 = f"{sum(k == 1 for k in ranks)}/{len(ranks)}" if ranks else ""
        lines.append(f"| {c} | {n['accepted']} | {n['revised']} | {n['rejected']} | {rank} | {top1} |")
    errors = sum(r["status"] == "error" for r in rows)
    lines.append(f"| (errors) | {errors} | | | | |")
    return lines


def check_lines(rows: list[dict]) -> list[str]:
    ranks = [r["test_rank"] for r in rows if r["status"] == "accepted" and "test_rank" in r]
    if not ranks:
        return []
    top1 = sum(k == 1 for k in ranks)
    top2 = sum(k <= 2 for k in ranks)
    return [
        f"- Accepted neurons with one of the 8 harm categories: {len(ranks)}.",
        f"  - Median rank of their own category on harmful_test: {statistics.median(ranks):g} of 8 (chance 4.5).",
        f"  - Top-1: {top1}/{len(ranks)} ({100 * top1 / len(ranks):.0f}%, chance 12.5%). "
        f"Top-2: {top2}/{len(ranks)} ({100 * top2 / len(ranks):.0f}%, chance 25%).",
    ]


def neuron_table(rows: list[dict]) -> list[str]:
    lines = [
        "| id | layer/neuron | pole | category | review | test rank | label |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        review = r["status"] if r["status"] != "revised" else f"revised to {r['reviewer_category']}"
        lines.append(
            f"| {r['id']} | L{r['layer']}/{r['neuron']} | {r['pole']} | {r['category']} | {review} | "
            f"{r.get('test_rank', '')} | {(r['label'] or '').replace('|', '/')} |"
        )
    return lines


def main():
    rows = neuron_rows()
    (HERE / "categories.json").write_text(json.dumps(rows, indent=1))
    lines = [
        "### Neurons per category and review verdict",
        "",
        *count_table(rows),
        "",
        "### Check against harmful_test (never seen by a judge)",
        "",
        *check_lines(rows),
        "",
        "### Every neuron",
        "",
        *neuron_table(rows),
        "",
    ]
    text = "\n".join(lines)
    (HERE / "results.md").write_text(text)
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
