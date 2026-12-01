"""Search the atlas by firing windows: does a context vector find concept poles when it is about the firing token?
On a sample. GPU, ~10 min.

    python experiments/atlas-search/window_search.py --k 100 300

- Why: the index's context vector embeds 3 whole passages with the firing-token markers removed, so it is about the
  passage's topic. Haiku picked by the marked token.
- Documents: every context of a pole (5 in the atlas), each cut to its firing window: the firing token and up to 8
  words before it (`atlas.firing_window`). One EmbeddingGemma vector per window. No label vectors.
- Queries: ~20 snippets per concept as the concept shows up in text, ending where a neuron should fire
  (window_queries.json; "User: Write a Python program that"). Encoded as documents too, so both sides are the same
  kind of text. A window's score is its best cosine over the snippets.
- Walk: sort all windows by score; go down the list and add a pole when its m-th window comes up (m of 5; Haiku
  needed 2 of 3), until K poles. With m = 1, one matching window was enough, and A failed (0.51; see README).
- Pool: the Haiku picks of A, B, C plus 100k random poles (seed 0). Picks found within the pool are a relative
  measure. Random poles may be on-concept too.
- Baselines on the same pool, from the EmbeddingGemma index with the description query (pick_by_search.QUERIES):
  label only, whole contexts only. And the windows with the description query, to separate document and query.
- Writes picks_window<m>_k<k>/ (picks from the pool) for direction_cosines.py and evaluate.py.
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch
from pick_by_search import ATLAS, HAIKU, QUERIES
from safetensors.torch import load_file
from sentence_transformers import SentenceTransformer

from emotion_neurons import atlas as atlas_files
from emotion_neurons.atlas_search import DEFAULT_MODEL, index_path

HERE = Path(__file__).parent
CONCEPTS = list(QUERIES)
POOL_RANDOM = 100_000
KS = [100, 300, 1000]


def haiku_picks(concept: str) -> list[str]:
    return json.loads((HAIKU / f"{concept}.json").read_text())["picked"]


def index_ids() -> list[str]:
    return pd.read_parquet(index_path(ATLAS, DEFAULT_MODEL).with_suffix(".ids.parquet")).id.tolist()


def pool_ids(all_ids: list[str]) -> list[str]:
    positives = {i for c in CONCEPTS for i in haiku_picks(c)}
    rest = sorted(set(all_ids) - positives)
    return sorted(positives) + random.Random(0).sample(rest, POOL_RANDOM)


def has_words(window: str) -> bool:
    """Empty windows (the firing token is <bos> or a newline at the start) and windows with no letters ("[", digits)
    are dropped: their embeddings carry no meaning but still scored high against every snippet (0/6951+ took 44% of
    the A direction from 3 empty windows of 5)."""
    return sum(ch.isalpha() for ch in window) >= 3


def pool_windows(ids: list[str]) -> tuple[list[str], torch.Tensor]:
    """Every firing window of the pool, and the pool row of the pole each came from."""
    contexts = atlas_files.contexts(ATLAS).set_index("id").contexts.loc[ids]
    windows, owner = [], []
    for row, text in enumerate(contexts.fillna("")):
        for c in atlas_files.all_contexts(text):
            w = atlas_files.firing_window(c)
            if has_words(w):
                windows.append(w)
                owner.append(row)
    return windows, torch.tensor(owner)


def first_k_poles(scores: torch.Tensor, owner: torch.Tensor, k: int, windows_needed: int = 1) -> list[int]:
    """Walk windows from best to worst; add a pole when its `windows_needed`-th window shows up, until k poles.

    windows_needed = 1 lets a pole in on one matching window of 5; polysemantic poles with one coding context then
    get in (0/5349+ fires on "Have" and "latest", one of its 5 windows is a PowerShell request). The Haiku pickers
    needed the firing token on-concept in 2 of 3 contexts.
    """
    walk = pd.Series(owner[scores.argsort(descending=True).cpu()].numpy())
    seen = walk.groupby(walk).cumcount() + 1
    return walk[seen == windows_needed].tolist()[:k]


def found(rows: list[int], ids: list[str], concept: str) -> str:
    wanted = set(haiku_picks(concept))
    return " ".join(f"{len(wanted & {ids[r] for r in rows[:k]}):4d}" for k in KS)


class Encoder:
    def __init__(self):
        self.model = SentenceTransformer(DEFAULT_MODEL, device="cuda")

    def documents(self, texts: list[str]) -> torch.Tensor:
        return self.model.encode_document(
            texts, batch_size=1024, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False
        ).float()

    def query(self, text: str) -> torch.Tensor:
        return self.model.encode_query([text], convert_to_tensor=True, normalize_embeddings=True)[0].float()


def index_vectors(ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    path = index_path(ATLAS, DEFAULT_MODEL)
    t = load_file(str(path))
    row = {i: n for n, i in enumerate(index_ids())}
    rows = torch.tensor([row[i] for i in ids])
    return t["label"][rows].float().cuda(), t["context"][rows].float().cuda()


def show_top(scores: torch.Tensor, windows: list[str], owner: torch.Tensor, ids: list[str], concept: str, n: int = 15):
    wanted = set(haiku_picks(concept))
    for w in scores.argsort(descending=True)[:n].tolist():
        pole = ids[int(owner[w])]
        print(f"    {float(scores[w]):.3f} {pole:12s} {'HAIKU' if pole in wanted else '     '} {windows[w][-70:]!r}")


def main():
    torch.set_grad_enabled(False)
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, nargs="+", default=[100, 300])
    parser.add_argument("--windows-needed", type=int, default=3, help="windows of a pole that must come up in the walk")
    args = parser.parse_args()
    ids = pool_ids(index_ids())
    windows, owner = pool_windows(ids)
    print(f"pool: {len(ids)} poles, {len(windows)} firing windows; columns: Haiku picks in the first {KS} poles", flush=True)
    encoder = Encoder()
    label, context = index_vectors(ids)
    window_vectors = encoder.documents(windows)
    snippets = json.loads((HERE / "window_queries.json").read_text())
    every_row = torch.arange(len(ids))
    for concept in CONCEPTS:
        description = encoder.query(QUERIES[concept])
        by_snippets = (window_vectors @ encoder.documents(snippets[concept]).T).max(1).values
        print(f"\n{concept}: {len(haiku_picks(concept))} Haiku picks", flush=True)
        print("  label, description query          ", found(first_k_poles(label @ description, every_row, max(KS)), ids, concept))
        print(
            "  whole contexts, description query ", found(first_k_poles(context @ description, every_row, max(KS)), ids, concept)
        )
        print(
            "  windows, description query        ",
            found(first_k_poles(window_vectors @ description, owner, max(KS)), ids, concept),
        )
        for m in (1, 2, 3):
            print(f"  windows, snippet queries, {m} of 5   ", found(first_k_poles(by_snippets, owner, max(KS), m), ids, concept))
        show_top(by_snippets, windows, owner, ids, concept)
        rows = first_k_poles(by_snippets, owner, max(args.k), args.windows_needed)
        for k in args.k:
            out = HERE / f"picks_window{args.windows_needed}_k{k}"
            out.mkdir(exist_ok=True)
            (out / f"{concept}.json").write_text(json.dumps({"theme": concept, "picked": [ids[r] for r in rows[:k]]}, indent=1))


if __name__ == "__main__":
    main()
