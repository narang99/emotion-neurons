"""HyDE: search the atlas with hypothetical atlas records instead of a concept description. GPU, ~2 min.

    python experiments/atlas-search/hyde.py --k 100 300

- Why: the description query ("a request to write a program") does not look like an atlas record, and the small
  embedder matched surface words. A fake record (label plus firing contexts) is matched document to document.
- hyde_records.json: 16 fake records for A and B, 8 for C, written by Claude without looking at the Haiku picks.
  Varied firing tokens (Write, Implement, script, function, how do I, ...), languages and phrasings.
- A pole's score is its best min(label, context) over the records (`AtlasIndex.search_by_records`).
- Reports the overlap with the Haiku context-checked picks (picks_v2) at k = 100, 300, 1000, 3000, next to the
  single description query of pick_by_search.py. Writes picks_hyde_k<k>/ for the AUROC evaluation.
"""

import argparse
import json
from pathlib import Path

from pick_by_search import ATLAS, HAIKU, QUERIES

from emotion_neurons.atlas_search import AtlasIndex, label_text

HERE = Path(__file__).parent
RECALL_KS = [100, 300, 1000, 3000]


def records(concept: str) -> list[tuple[str, str]]:
    raw = json.loads((HERE / "hyde_records.json").read_text())[concept]
    return [(label_text(r["fires"], r["writes"]), " | ".join(r["contexts"])) for r in raw]


def haiku_picks(concept: str) -> set[str]:
    return set(json.loads((HAIKU / f"{concept}.json").read_text())["picked"])


def overlaps(ids: list[str], haiku: set[str]) -> str:
    return "  ".join(f"top{k}: {len(haiku & set(ids[:k]))}" for k in RECALL_KS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, nargs="+", default=[100, 300])
    args = parser.parse_args()
    index = AtlasIndex.load(ATLAS)
    for concept in QUERIES:
        haiku = haiku_picks(concept)
        hyde = index.search_by_records(records(concept), max(RECALL_KS))
        plain = index.search(QUERIES[concept], max(RECALL_KS))
        print(f"\n{concept}: Haiku picks {len(haiku)}")
        print("  description query:", overlaps(plain.id.tolist(), haiku))
        print("  HyDE records:     ", overlaps(hyde.id.tolist(), haiku))
        for k in args.k:
            out = HERE / f"picks_hyde_k{k}"
            out.mkdir(exist_ok=True)
            hyde.head(k).to_parquet(out / f"hits_{concept}.parquet")
            (out / f"{concept}.json").write_text(json.dumps({"theme": concept, "picked": hyde.id.head(k).tolist()}, indent=1))


if __name__ == "__main__":
    main()
