from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .database import execute_select, validate_read_only_sql
from .embeddings import EmbeddingModel
from .llm import OllamaClient, extract_sql, generate_sql_with_fallback
from .schema import SchemaChunk, build_schema_chunks, render_context
from .vector_store import VectorStore


@dataclass
class RagResult:
    question: str
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    retrieved_chunks: list[SchemaChunk]


class NL2SQLRag:
    def __init__(
        self,
        db_path: Path,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        llm_client: OllamaClient,
        allow_llm_fallback: bool = True,
    ) -> None:
        self.db_path = db_path
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.allow_llm_fallback = allow_llm_fallback

    def index_schema(self) -> int:
        chunks = build_schema_chunks(self.db_path)
        embeddings = self.embedding_model.embed([chunk.text for chunk in chunks])
        self.vector_store.add(chunks, embeddings)
        return len(chunks)

    def ask(self, question: str, top_k: int = 4, row_limit: int = 100) -> RagResult:
        query_embedding = self.embedding_model.embed([question])[0]
        retrieved_chunks = self.vector_store.search(query_embedding, top_k=top_k)

        if not retrieved_chunks:
            retrieved_chunks = build_schema_chunks(self.db_path)

        schema_context = render_context(retrieved_chunks)
        raw_sql = generate_sql_with_fallback(
            self.llm_client,
            question=question,
            schema_context=schema_context,
            allow_fallback=self.allow_llm_fallback,
        )
        sql = validate_read_only_sql(extract_sql(raw_sql))
        columns, rows = execute_select(self.db_path, sql, limit=row_limit)
        return RagResult(
            question=question,
            sql=sql,
            columns=columns,
            rows=rows,
            retrieved_chunks=retrieved_chunks,
        )
