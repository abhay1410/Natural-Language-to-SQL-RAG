from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from .embeddings import Embedding, cosine_similarity
from .schema import SchemaChunk


class VectorStore(Protocol):
    def add(self, chunks: list[SchemaChunk], embeddings: list[Embedding]) -> None:
        ...

    def search(self, query_embedding: Embedding, top_k: int) -> list[SchemaChunk]:
        ...


class JsonVectorStore:
    def __init__(self, path: Path) -> None:
        self.path = path.with_suffix(".json")
        self.records: list[dict[str, object]] = []
        if self.path.exists():
            self.records = json.loads(self.path.read_text(encoding="utf-8"))

    def add(self, chunks: list[SchemaChunk], embeddings: list[Embedding]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = [
            {"chunk": asdict(chunk), "embedding": embedding}
            for chunk, embedding in zip(chunks, embeddings)
        ]
        self.path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")

    def search(self, query_embedding: Embedding, top_k: int) -> list[SchemaChunk]:
        scored = []
        for record in self.records:
            embedding = record["embedding"]
            if isinstance(embedding, list):
                scored.append((cosine_similarity(query_embedding, embedding), record["chunk"]))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [_chunk_from_dict(chunk) for _, chunk in scored[:top_k] if isinstance(chunk, dict)]


class FaissVectorStore:
    def __init__(self, path: Path) -> None:
        import faiss

        self.faiss = faiss
        self.path = path
        self.index_path = path.with_suffix(".faiss")
        self.meta_path = path.with_suffix(".meta.json")
        self.index = None
        self.chunks: list[SchemaChunk] = []
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.chunks = [_chunk_from_dict(item) for item in json.loads(self.meta_path.read_text(encoding="utf-8"))]

    def add(self, chunks: list[SchemaChunk], embeddings: list[Embedding]) -> None:
        import numpy as np

        if not embeddings:
            return
        vectors = np.array(embeddings, dtype="float32")
        index = self.faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(index, str(self.index_path))
        self.meta_path.write_text(json.dumps([asdict(chunk) for chunk in chunks], indent=2), encoding="utf-8")
        self.index = index
        self.chunks = chunks

    def search(self, query_embedding: Embedding, top_k: int) -> list[SchemaChunk]:
        import numpy as np

        if self.index is None:
            return []
        query = np.array([query_embedding], dtype="float32")
        _, indexes = self.index.search(query, top_k)
        return [self.chunks[index] for index in indexes[0] if 0 <= index < len(self.chunks)]


class ChromaVectorStore:
    def __init__(self, path: Path) -> None:
        import chromadb

        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection("schema_chunks")

    def add(self, chunks: list[SchemaChunk], embeddings: list[Embedding]) -> None:
        if not chunks:
            return
        ids = [chunk.chunk_id for chunk in chunks]
        try:
            self.collection.delete(ids=ids)
        except Exception:
            pass
        self.collection.add(
            ids=ids,
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
            embeddings=embeddings,
        )

    def search(self, query_embedding: Embedding, top_k: int) -> list[SchemaChunk]:
        result = self.collection.query(query_embeddings=[query_embedding], n_results=top_k)
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        return [
            SchemaChunk(
                chunk_id=chunk_id,
                table_name=str(metadata.get("table_name", "")),
                text=document,
                metadata={str(key): str(value) for key, value in metadata.items()},
            )
            for chunk_id, document, metadata in zip(ids, documents, metadatas)
        ]


def load_vector_store(backend: str, path: Path) -> VectorStore:
    if backend == "chroma":
        try:
            return ChromaVectorStore(path)
        except Exception:
            return JsonVectorStore(path)

    if backend == "faiss":
        try:
            return FaissVectorStore(path)
        except Exception:
            return JsonVectorStore(path)

    return JsonVectorStore(path)


def _chunk_from_dict(data: dict[str, object]) -> SchemaChunk:
    metadata = data.get("metadata", {})
    return SchemaChunk(
        chunk_id=str(data.get("chunk_id", "")),
        table_name=str(data.get("table_name", "")),
        text=str(data.get("text", "")),
        metadata={str(key): str(value) for key, value in metadata.items()} if isinstance(metadata, dict) else {},
    )
