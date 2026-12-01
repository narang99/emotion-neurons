"""Semantic search over a neuron atlas: which poles are about a concept? Issue #96.

Replaces the keyword prefilter and LLM pickers. Every pole is embedded twice, once from its label and once from its
top firing contexts, with a small open embedding model (EmbeddingGemma, ~300M parameters). A query is embedded once
and scored against both.

- Why two embeddings: atlas labels partly describe what a pole writes, not what fires it. Of 22 label-picked "defend
  infrastructure" poles of Gemma-4-12B, 7 fired on URL paths, API dates or sports. A pole must match on its label AND
  on its contexts, so the score is the smaller of the two similarities.
- Texts:
  - label: "fires: <fires>. writes: <writes>";
  - contexts: the pole's 3 strongest firing contexts, joined, the firing token unmarked.
- EmbeddingGemma takes task prompts: documents are encoded with `encode_document`, queries with `encode_query`
  (sentence-transformers adds the model's own prompt prefixes). Vectors are unit length, so a dot product is a cosine.
- The index is two float16 matrices [pole, dim] and the pole ids, in runs/atlas/<atlas>/index_<model slug>.safetensors.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from jaxtyping import Float
from safetensors.torch import load_file, save_file
from torch import Tensor

from . import atlas as atlas_files

DEFAULT_MODEL = "google/embeddinggemma-300m"

Vectors = Float[Tensor, "pole dim"]


def model_slug(model: str) -> str:
    return model.split("/")[-1].lower()


def label_text(fires: str, writes: str) -> str:
    return f"fires: {fires}. writes: {writes}"


def context_text(contexts: str) -> str:
    text = " | ".join(atlas_files.top_contexts(contexts))
    for marker in ("⟦", "⟧", "<bos>"):
        text = text.replace(marker, "")
    return text.replace("⏎", " ")


def index_path(atlas: str, model: str) -> Path:
    return atlas_files.ATLASES / atlas / f"index_{model_slug(model)}.safetensors"


def load_encoder(model: str, device: str = "cuda"):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model, device=device)


def encode_documents(encoder, texts: list[str], batch_size: int) -> Vectors:
    vectors = encoder.encode_document(
        texts, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=True
    )
    return vectors.half().cpu()


def build(atlas: str, model: str = DEFAULT_MODEL, batch_size: int = 512) -> Path:
    """Embed every pole's label and contexts; save the index."""
    frame = atlas_files.labels(atlas).merge(atlas_files.contexts(atlas), on="id", how="left")
    encoder = load_encoder(model)
    label_vectors = encode_documents(
        encoder, [label_text(f, w) for f, w in zip(frame.fires.fillna(""), frame.writes.fillna(""))], batch_size
    )
    context_vectors = encode_documents(encoder, [context_text(c) for c in frame.contexts.fillna("")], batch_size)
    path = index_path(atlas, model)
    save_file({"label": label_vectors.contiguous(), "context": context_vectors.contiguous()}, str(path))
    frame[["id"]].to_parquet(path.with_suffix(".ids.parquet"))
    return path


@dataclass
class AtlasIndex:
    ids: list[str]
    label: Vectors
    context: Vectors
    encoder: object

    @classmethod
    def load(cls, atlas: str, model: str = DEFAULT_MODEL, device: str = "cuda") -> "AtlasIndex":
        path = index_path(atlas, model)
        t = load_file(str(path))
        ids = pd.read_parquet(path.with_suffix(".ids.parquet")).id.tolist()
        return cls(ids=ids, label=t["label"].to(device), context=t["context"].to(device), encoder=load_encoder(model, device))

    def query_vector(self, text: str) -> Tensor:
        q = self.encoder.encode_query([text], convert_to_tensor=True, normalize_embeddings=True)[0]
        return q.to(self.label.device, self.label.dtype)

    def similarities(self, text: str) -> tuple[Tensor, Tensor]:
        """(label similarity, context similarity) of every pole to one query."""
        q = self.query_vector(text)
        return (self.label @ q).float(), (self.context @ q).float()

    def record_similarities(self, label: str, contexts: str) -> tuple[Tensor, Tensor]:
        """(label similarity, context similarity) of every pole to one hypothetical record (HyDE).

        The fake record is encoded as a document, like the real ones: its label against the label vectors, its
        contexts against the context vectors. Document to document, so the query is in the documents' distribution.
        """
        v = self.encoder.encode_document([label, contexts], convert_to_tensor=True, normalize_embeddings=True)
        v = v.to(self.label.device, self.label.dtype)
        return (self.label @ v[0]).float(), (self.context @ v[1]).float()

    def search(self, text: str | list[str], k: int = 100) -> pd.DataFrame:
        """The k poles whose label and contexts both match best: id, label_sim, context_sim, score.

        Several queries (one per way the concept shows up): a pole's score is its best min(label, context) over them,
        and label_sim / context_sim are taken from that best query.
        """
        queries = [text] if isinstance(text, str) else text
        return self.best_of([self.similarities(q) for q in queries], k)

    def search_by_records(self, records: list[tuple[str, str]], k: int = 100) -> pd.DataFrame:
        """As `search`, with hypothetical (label text, contexts text) records instead of query texts."""
        return self.best_of([self.record_similarities(label, contexts) for label, contexts in records], k)

    def best_of(self, similarities: list[tuple[Tensor, Tensor]], k: int) -> pd.DataFrame:
        best_score = best_label = best_context = None
        for label_sim, context_sim in similarities:
            score = torch.minimum(label_sim, context_sim)
            if best_score is None:
                best_score, best_label, best_context = score, label_sim, context_sim
            else:
                better = score > best_score
                best_score = torch.where(better, score, best_score)
                best_label = torch.where(better, label_sim, best_label)
                best_context = torch.where(better, context_sim, best_context)
        label_sim, context_sim, score = best_label, best_context, best_score
        top = score.topk(k).indices.cpu()
        return pd.DataFrame(
            {
                "id": [self.ids[i] for i in top.tolist()],
                "label_sim": label_sim.cpu()[top].numpy(),
                "context_sim": context_sim.cpu()[top].numpy(),
                "score": score.cpu()[top].numpy(),
            }
        )


RERANKER = "Qwen/Qwen3-Reranker-0.6B"
RERANK_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
RERANK_INSTRUCTION = (
    "Given a concept, judge whether this language-model neuron fires on text about the concept. Decide from its firing "
    "contexts (the firing token is marked) first and its label second; a label that its contexts do not support is a no."
)


def neuron_document(fires: str, writes: str, note: str, contexts: str) -> str:
    shown = "\n".join(f"- {c}" for c in atlas_files.top_contexts(contexts))
    return f"Label: fires on {fires}; writes {writes}.\nLabeller's note: {note}\nFiring contexts:\n{shown}"


class Reranker:
    """Qwen3-Reranker: P("yes") that a document meets a query, read jointly (a cross-encoder), from the model card's
    prompt format. Slower per pair than embeddings, so it reranks a shortlist from AtlasIndex.search."""

    def __init__(self, model: str = RERANKER, device: str = "cuda", batch_size: int = 32):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).to(device).eval()
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")
        self.batch_size = batch_size

    def prompt(self, query: str, document: str, instruction: str) -> str:
        body = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
        return (
            f"<|im_start|>system\n{RERANK_SYSTEM}<|im_end|>\n<|im_start|>user\n{body}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    @torch.no_grad()
    def scores(self, query: str, documents: list[str], instruction: str = RERANK_INSTRUCTION) -> Tensor:
        out = []
        for s in range(0, len(documents), self.batch_size):
            texts = [self.prompt(query, d, instruction) for d in documents[s : s + self.batch_size]]
            batch = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(
                self.model.device
            )
            logits = self.model(**batch).logits[:, -1, [self.no, self.yes]].float()
            out.append(logits.softmax(-1)[:, 1].cpu())
        return torch.cat(out)
