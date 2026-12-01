"""Embed every pole of a neuron atlas (label and top contexts) for semantic search. GPU.

    python scripts/build_atlas_index.py --atlas gemma-4-12b [--model google/embeddinggemma-300m]

See emotion_neurons.atlas_search. Needs runs/atlas/<atlas>/{labels,acts}/ and, for EmbeddingGemma, an HF token with
the model's licence accepted.
"""

import argparse

from emotion_neurons.atlas_search import DEFAULT_MODEL, build


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    print(f"[index] {build(args.atlas, args.model, args.batch_size)}", flush=True)


if __name__ == "__main__":
    main()
