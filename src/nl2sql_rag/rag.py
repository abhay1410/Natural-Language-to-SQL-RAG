from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings
from .database import UnsafeQueryError, execute_select
from .embeddings import EmbeddingModel, load_embedding_model
from .llm import QueryFeedback, SQLClient, build_sql_client, extract_sql
from .schema import SchemaChunk, build_schema_chunks, render_context
from .vector_store import VectorStore, load_vector_store


MAX_SQL_ATTEMPTS = 3


class QueryFailedError(RuntimeError):
    """The model could not produce a working SQL query within the attempt limit."""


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
        llm_client: SQLClient,
        *,
        include_sample_rows: bool = True,
    ) -> None:
        self.db_path = db_path
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.include_sample_rows = include_sample_rows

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

        schema_context = render_context(retrieved_chunks, include_sample_rows=self.include_sample_rows)
        feedback = None
        attempt = 1
        while True:
            raw_sql = self.llm_client.generate_sql(question, schema_context, feedback=feedback)
            sql = extract_sql(raw_sql)
            try:
                columns, rows = execute_select(self.db_path, sql, limit=row_limit)
            except (UnsafeQueryError, sqlite3.Error) as exc:
                if attempt == MAX_SQL_ATTEMPTS:
                    raise QueryFailedError(f"No working SQL after {attempt} attempts. Last error: {exc}") from exc
                feedback = QueryFeedback(sql=sql, error=str(exc))
                attempt += 1
                continue

            return RagResult(
                question=question,
                sql=sql,
                columns=columns,
                rows=rows,
                retrieved_chunks=retrieved_chunks,
            )


def build_rag(settings: Settings) -> NL2SQLRag:
    llm_client = build_sql_client(settings)
    return NL2SQLRag(
        db_path=settings.db_path,
        embedding_model=load_embedding_model(settings.embedding_model),
        vector_store=load_vector_store(settings.vector_backend, settings.vector_index_path),
        llm_client=llm_client,
        include_sample_rows=settings.llm_provider == "ollama",
    )
