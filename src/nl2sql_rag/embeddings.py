from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass


Embedding = list[float]


class EmbeddingModel:
    def embed(self, texts: list[str]) -> list[Embedding]:
        raise NotImplementedError


@dataclass
class SentenceTransformerEmbeddingModel(EmbeddingModel):
    model_name: str

    def __post_init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)

    def embed(self, texts: list[str]) -> list[Embedding]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vector.astype(float).tolist() for vector in vectors]


class HashEmbeddingModel(EmbeddingModel):
    """Small deterministic fallback used when sentence-transformers is absent."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[Embedding]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> Embedding:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def load_embedding_model(model_name: str) -> EmbeddingModel:
    if model_name.lower() == "hash":
        return HashEmbeddingModel()
    try:
        return SentenceTransformerEmbeddingModel(model_name)
    except Exception:
        return HashEmbeddingModel()


def cosine_similarity(left: Embedding, right: Embedding) -> float:
    if not left or not right:
        return 0.0
    length = min(len(left), len(right))
    return sum(left[i] * right[i] for i in range(length))
