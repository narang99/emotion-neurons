"""EmbeddingGemma shortlist, Qwen3-Reranker order: the recipe of atlas-concept-directions with reranked poles. GPU.

    python experiments/atlas-search/rerank.py --shortlist 1000 --k 100 300

- Shortlist: the top --shortlist poles per concept from the single-query search (pick_by_search.QUERIES).
- Rerank: Qwen3-Reranker-0.6B reads the concept definition and each pole's label, the labeller's note and its 3 top
  firing contexts, and gives P(yes) that the pole fires on text about the concept (emotion_neurons.atlas_search.Reranker).
- Keeps the top k by P(yes); writes picks_rerank_k<k>/<concept>.json (format of picks_v2) and reranked_<concept>.parquet.
"""

import argparse
import json
from pathlib import Path

from pick_by_search import ATLAS, HAIKU, QUERIES

from emotion_neurons import atlas
from emotion_neurons.atlas_search import AtlasIndex, Reranker, neuron_document

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist", type=int, default=1000)
    parser.add_argument("--k", type=int, nargs="+", default=[100, 300])
    args = parser.parse_args()
    index = AtlasIndex.load(ATLAS)
    labels = atlas.labels(ATLAS).set_index("id")
    contexts = atlas.contexts(ATLAS).set_index("id")
    shortlists = {c: index.search(q, args.shortlist) for c, q in QUERIES.items()}
    del index
    reranker = Reranker()
    for concept, hits in shortlists.items():
        docs = [
            neuron_document(labels.at[i, "fires"], labels.at[i, "writes"], labels.at[i, "note"], contexts.at[i, "contexts"])
            for i in hits.id
        ]
        hits["p_yes"] = reranker.scores(QUERIES[concept], docs).numpy()
        hits = hits.sort_values("p_yes", ascending=False).reset_index(drop=True)
        hits.to_parquet(HERE / f"reranked_{concept}.parquet")
        haiku = set(json.loads((HAIKU / f"{concept}.json").read_text())["picked"])
        for k in args.k:
            out = HERE / f"picks_rerank_k{k}"
            out.mkdir(exist_ok=True)
            top = hits.head(k)
            (out / f"{concept}.json").write_text(json.dumps({"theme": concept, "picked": top.id.tolist()}, indent=1))
            print(
                f"[{concept} k={k}] P(yes) {top.p_yes.min():.2f}-{top.p_yes.max():.2f}; {len(haiku & set(top.id))} in the Haiku picks; "
                f"{int((hits.p_yes > 0.5).sum())} of {len(hits)} shortlisted above 0.5",
                flush=True,
            )


if __name__ == "__main__":
    main()
