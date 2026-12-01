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

    def search(self, text: str, k: int = 100) -> pd.DataFrame:
        """The k poles whose label and contexts both match the query best: id, label_sim, context_sim, score."""
        q = self.query_vector(text)
        label_sim, context_sim = (self.label @ q).float(), (self.context @ q).float()
        score = torch.minimum(label_sim, context_sim)
        top = score.topk(k).indices.cpu()
        return pd.DataFrame(
            {
                "id": [self.ids[i] for i in top.tolist()],
                "label_sim": label_sim.cpu()[top].numpy(),
                "context_sim": context_sim.cpu()[top].numpy(),
                "score": score.cpu()[top].numpy(),
            }
        )
