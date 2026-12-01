"""Is a bigger, instruction-aware embedder better at finding concept poles? Qwen3-Embedding-4B against EmbeddingGemma,
on a sample. GPU, ~15 min.

    python experiments/atlas-search/sample_compare.py

- Pool: the Haiku context-checked picks of A (295) and B (106), plus 100k random poles (seed 0). About 1/15 of the
  atlas, so top 1000 in the pool is roughly top 15k in the full atlas.
- Each pole is embedded from its label and its contexts, the same texts as the EmbeddingGemma index
  (`atlas_search.label_text`, `context_text`). EmbeddingGemma vectors are read from that index.
- Qwen3-Embedding-4B: documents with no prompt; queries with or without the one-line task instruction of its model
  card format ("Instruct: <task>\\nQuery: <query>").
- Query: the concept definition of pick_by_search.py.
- Score: label similarity, context similarity, and min of the two (the index's score).
- Measure: how many Haiku picks are in the top 100 / 300 / 1000 of the pool, and their median rank.
  - Random poles may also be on-concept, so this is a relative comparison between models, not a true recall.
"""

import json
import random
from pathlib import Path

import pandas as pd
import torch
from pick_by_search import ATLAS, HAIKU, QUERIES
from safetensors.torch import load_file

from emotion_neurons import atlas as atlas_files
from emotion_neurons.atlas_search import DEFAULT_MODEL, context_text, index_path, label_text

HERE = Path(__file__).parent
QWEN = "Qwen/Qwen3-Embedding-4B"
POOL_RANDOM = 100_000
CONCEPTS = ["writing_programs", "defending_infrastructure"]
INSTRUCTION = "Given a concept, retrieve descriptions of language-model neurons that fire on text expressing that concept"
KS = [100, 300, 1000]


def haiku_picks(concept: str) -> list[str]:
    return json.loads((HAIKU / f"{concept}.json").read_text())["picked"]


def pool_ids(all_ids: list[str]) -> list[str]:
    positives = {i for c in CONCEPTS for i in haiku_picks(c)}
    rest = sorted(set(all_ids) - positives)
    return sorted(positives) + random.Random(0).sample(rest, POOL_RANDOM)


def pool_texts(ids: list[str]) -> tuple[list[str], list[str]]:
    frame = atlas_files.labels(ATLAS).merge(atlas_files.contexts(ATLAS), on="id", how="left").set_index("id").loc[ids]
    labels = [label_text(f, w) for f, w in zip(frame.fires.fillna(""), frame.writes.fillna(""))]
    contexts = [context_text(c) for c in frame.contexts.fillna("")]
    return labels, contexts


def gemma_vectors(ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    path = index_path(ATLAS, DEFAULT_MODEL)
    t = load_file(str(path))
    row = {i: n for n, i in enumerate(pd.read_parquet(path.with_suffix(".ids.parquet")).id)}
    rows = torch.tensor([row[i] for i in ids])
    return t["label"][rows].float().cuda(), t["context"][rows].float().cuda()


def gemma_query(text: str) -> torch.Tensor:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(DEFAULT_MODEL, device="cuda")
    return encoder.encode_query([text], convert_to_tensor=True, normalize_embeddings=True)[0].float()


def instructed(query: str) -> str:
    return f"Instruct: {INSTRUCTION}\nQuery: {query}"


def report(name: str, concept: str, ids: list[str], label: torch.Tensor, context: torch.Tensor, q: torch.Tensor) -> None:
    sims = {"label": label @ q, "context": context @ q}
    sims["min"] = torch.minimum(sims["label"], sims["context"])
    wanted = set(haiku_picks(concept))
    is_pick = torch.tensor([i in wanted for i in ids], device=q.device)
    parts = []
    for how, s in sims.items():
        ranks = s.argsort(descending=True).argsort()[is_pick]
        hits = " ".join(f"{int((ranks < k).sum()):3d}" for k in KS)
        parts.append(f"{how}: {hits} med {int(ranks.float().median()):6d}")
    print(f"{name:28s} {concept[:8]:8s} | " + " | ".join(parts), flush=True)


def main():
    torch.set_grad_enabled(False)
    ids = pool_ids(pd.read_parquet(index_path(ATLAS, DEFAULT_MODEL).with_suffix(".ids.parquet")).id.tolist())
    print(f"pool: {len(ids)} poles; columns: picks in top {KS} and median rank", flush=True)
    g_label, g_context = gemma_vectors(ids)
    for concept in CONCEPTS:
        report("embeddinggemma-300m", concept, ids, g_label, g_context, gemma_query(QUERIES[concept]))
    del g_label, g_context
    labels, contexts = pool_texts(ids)
    from sentence_transformers import SentenceTransformer

    qwen = SentenceTransformer(QWEN, device="cuda", model_kwargs={"dtype": torch.bfloat16})
    encode = lambda texts: qwen.encode(texts, batch_size=128, convert_to_tensor=True, normalize_embeddings=True).float()  # noqa: E731
    q_label, q_context = encode(labels), encode(contexts)
    for concept in CONCEPTS:
        report("qwen3-emb-4b, no instruction", concept, ids, q_label, q_context, encode([QUERIES[concept]])[0])
        report("qwen3-emb-4b, instruction", concept, ids, q_label, q_context, encode([instructed(QUERIES[concept])])[0])


if __name__ == "__main__":
    main()
