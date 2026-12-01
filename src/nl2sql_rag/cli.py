from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from .config import Settings
from .database import execute_select
from .llm import ProviderError
from .rag import QueryFailedError, build_rag
from .sample_data import create_sample_database
from .schema import build_schema_chunks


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
        try:
            columns, rows = execute_select(settings.db_path, args.query, limit=args.limit)
        except (ValueError, sqlite3.Error) as exc:
            print(f"Query failed: {exc}", file=sys.stderr)
            return 1
        print_table(columns, rows)
        return 0

    if args.command == "ask":
        try:
            rag = build_rag(settings)
            result = rag.ask(args.question, top_k=args.top_k or settings.top_k, row_limit=args.limit)
        except (ProviderError, QueryFailedError, ValueError, sqlite3.Error) as exc:
            print(f"Query failed: {exc}", file=sys.stderr)
            return 1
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
