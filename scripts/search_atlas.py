"""Search a neuron atlas index for the poles about a concept. GPU (small).

    python scripts/search_atlas.py --atlas gemma-4-12b --query "software that blocks attacks on servers" --k 20

Prints each hit with its label and first context. See emotion_neurons.atlas_search.
"""

import argparse

from emotion_neurons import atlas
from emotion_neurons.atlas_search import DEFAULT_MODEL, AtlasIndex


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    hits = AtlasIndex.load(args.atlas, args.model).search(args.query, args.k)
    labels = atlas.labels(args.atlas).set_index("id")
    ctx = atlas.contexts(args.atlas).set_index("id")
    for r in hits.itertuples():
        x = labels.loc[r.id]
        print(f"{r.score:.3f} (label {r.label_sim:.3f}, contexts {r.context_sim:.3f})  {r.id}  {x.fires}")
        print(f"      context: {atlas.top_contexts(ctx.loc[r.id].contexts, 1)[0]}")


if __name__ == "__main__":
    main()
