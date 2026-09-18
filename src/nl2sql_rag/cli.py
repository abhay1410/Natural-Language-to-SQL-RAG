from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings
from .database import execute_select
from .embeddings import load_embedding_model
from .llm import OllamaClient
from .rag import NL2SQLRag
from .sample_data import create_sample_database
from .schema import build_schema_chunks
from .vector_store import load_vector_store


def build_rag(settings: Settings) -> NL2SQLRag:
    embedding_model = load_embedding_model(settings.embedding_model)
    vector_store = load_vector_store(settings.vector_backend, settings.vector_index_path)
    llm_client = OllamaClient(settings.ollama_base_url, settings.ollama_model)
    return NL2SQLRag(
        db_path=settings.db_path,
        embedding_model=embedding_model,
        vector_store=vector_store,
        llm_client=llm_client,
        allow_llm_fallback=settings.allow_llm_fallback,
    )


def print_table(columns: list[str], rows: list[dict[str, object]]) -> None:
    try:
        from tabulate import tabulate

        print(tabulate([[row.get(column) for column in columns] for row in rows], headers=columns, tablefmt="github"))
    except Exception:
        print(columns)
        for row in rows:
            print([row.get(column) for column in columns])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Natural language to SQL RAG over SQLite.")
    parser.add_argument("--db", type=Path, help="Path to SQLite database.")
    parser.add_argument("--backend", choices=["faiss", "chroma", "json"], help="Vector backend.")

    subparsers = parser.add_subparsers(dest="command", required=True)
    init_parser = subparsers.add_parser("init-db", help="Create the sample SQLite database.")
    init_parser.add_argument("--db", type=Path, help="Path to SQLite database.")

    index_parser = subparsers.add_parser("index", help="Build vector index from SQLite schema.")
    index_parser.add_argument("--db", type=Path, help="Path to SQLite database.")
    index_parser.add_argument("--backend", choices=["faiss", "chroma", "json"], help="Vector backend.")

    ask_parser = subparsers.add_parser("ask", help="Ask a natural language question.")
    ask_parser.add_argument("question", help="Question to convert to SQL.")
    ask_parser.add_argument("--db", type=Path, help="Path to SQLite database.")
    ask_parser.add_argument("--backend", choices=["faiss", "chroma", "json"], help="Vector backend.")
    ask_parser.add_argument("--top-k", type=int, help="Number of schema chunks to retrieve.")
    ask_parser.add_argument("--limit", type=int, default=100, help="Maximum result rows.")

    sql_parser = subparsers.add_parser("sql", help="Execute a read-only SQL query.")
    sql_parser.add_argument("query", help="SQL query to execute.")
    sql_parser.add_argument("--db", type=Path, help="Path to SQLite database.")
    sql_parser.add_argument("--limit", type=int, default=100, help="Maximum result rows.")

    inspect_parser = subparsers.add_parser("inspect", help="Print schema chunks.")
    inspect_parser.add_argument("--db", type=Path, help="Path to SQLite database.")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    if args.db:
        settings = Settings(**{**settings.__dict__, "db_path": args.db})
    if args.backend:
        settings = Settings(**{**settings.__dict__, "vector_backend": args.backend})

    if args.command == "init-db":
        create_sample_database(settings.db_path)
        print(f"Created sample database: {settings.db_path}")
        return 0

    if args.command == "inspect":
        for chunk in build_schema_chunks(settings.db_path):
            print(chunk.text)
            print()
        return 0

    if args.command == "index":
        rag = build_rag(settings)
        count = rag.index_schema()
        print(f"Indexed {count} schema chunks using {type(rag.vector_store).__name__}.")
        return 0

    if args.command == "sql":
        columns, rows = execute_select(settings.db_path, args.query, limit=args.limit)
        print_table(columns, rows)
        return 0

    if args.command == "ask":
        rag = build_rag(settings)
        result = rag.ask(args.question, top_k=args.top_k or settings.top_k, row_limit=args.limit)
        print("Generated SQL:")
        print(result.sql)
        print()
        print("Results:")
        print_table(result.columns, result.rows)
        print()
        print("Retrieved schema tables:", ", ".join(chunk.table_name for chunk in result.retrieved_chunks))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
