"""How large must a search shortlist be to hold the poles Haiku found? On the window_search.py sample. GPU, ~5 min.

    python experiments/atlas-search/coverage.py

- For "embedding search shortlist, then Haiku judges": the shortlist must hold most good poles.
- Pool and methods as in window_search.py (Haiku picks of A, B, C plus 100k random poles). Per method, the share of
  Haiku picks within the first K poles of the pool.
- The pool is ~1/14.7 of the atlas. The random poles in the pool's top K stand for ~14.7x as many in the full atlas,
  so a pool K of 1000 is a full-atlas shortlist of very roughly 1000 + (1000 - picks found) * 13.7.
- "label + windows": the first K/2 poles of each, merged (union).
"""

import json

import torch
from pick_by_search import QUERIES
from window_search import (
    CONCEPTS,
    HERE,
    Encoder,
    first_k_poles,
    haiku_picks,
    index_ids,
    index_vectors,
    pool_ids,
    pool_windows,
)

KS = [300, 1000, 2000, 5000, 10000, 20000]
SCALE = 1_474_560 / 100_496


def coverage(rows: list[int], ids: list[str], concept: str) -> str:
    wanted = set(haiku_picks(concept))
    return " ".join(f"{len(wanted & {ids[r] for r in rows[:k]}) / len(wanted):5.0%}" for k in KS)


def merged(a: list[int], b: list[int], k: int) -> list[int]:
    return list(dict.fromkeys(a[: k // 2] + b[: k // 2]))


def main():
    torch.set_grad_enabled(False)
    ids = pool_ids(index_ids())
    windows, owner = pool_windows(ids)
    encoder = Encoder()
    label, context = index_vectors(ids)
    window_vectors = encoder.documents(windows)
    snippets = json.loads((HERE / "window_queries.json").read_text())
    every_row = torch.arange(len(ids))
    print("pool K:            " + " ".join(f"{k:>5d}" for k in KS))
    print("~ atlas shortlist: " + " ".join(f"{int(k * SCALE / 1000):>4d}k" for k in KS), flush=True)
    for concept in CONCEPTS:
        description = encoder.query(QUERIES[concept])
        by_snippets = (window_vectors @ encoder.documents(snippets[concept]).T).max(1).values
        ranked = {
            "label, description": first_k_poles(label @ description, every_row, max(KS)),
            "whole contexts": first_k_poles(context @ description, every_row, max(KS)),
            "min(label, contexts)": first_k_poles(torch.minimum(label @ description, context @ description), every_row, max(KS)),
            "windows, 2 of 5": first_k_poles(by_snippets, owner, max(KS), 2),
        }
        both = {k: merged(ranked["label, description"], ranked["windows, 2 of 5"], k) for k in KS}
        print(f"\n{concept} ({len(haiku_picks(concept))} Haiku picks)")
        for name, rows in ranked.items():
            print(f"  {name:22s}" + coverage(rows, ids, concept))
        wanted = set(haiku_picks(concept))
        print(
            f"  {'label + windows':22s}" + " ".join(f"{len(wanted & {ids[r] for r in both[k]}) / len(wanted):5.0%}" for k in KS)
        )


if __name__ == "__main__":
    main()
