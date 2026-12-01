from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .database import connect, quote_identifier


@dataclass(frozen=True)
class SchemaChunk:
    chunk_id: str
    table_name: str
    text: str
    metadata: dict[str, str]


def list_tables(db_path: Path) -> list[str]:
    with connect(db_path, read_only=True) as conn:
        rows = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name NOT GLOB 'sqlite_*'
            ORDER BY name
            """
        ).fetchall()
    return [row["name"] for row in rows]


def _table_columns(conn, table: str) -> list[dict[str, object]]:
    rows = conn.execute(f"PRAGMA table_info({quote_identifier(table)})").fetchall()
    return [dict(row) for row in rows]


def _foreign_keys(conn, table: str) -> list[dict[str, object]]:
    rows = conn.execute(f"PRAGMA foreign_key_list({quote_identifier(table)})").fetchall()
    return [dict(row) for row in rows]


def _sample_rows(conn, table: str, sample_size: int) -> list[dict[str, object]]:
    rows = conn.execute(f"SELECT * FROM {quote_identifier(table)} LIMIT ?", (sample_size,)).fetchall()
    return [dict(row) for row in rows]


def build_schema_chunks(db_path: Path, sample_rows: int = 3) -> list[SchemaChunk]:
    chunks: list[SchemaChunk] = []
    with connect(db_path, read_only=True) as conn:
        for table in list_tables(db_path):
            columns = _table_columns(conn, table)
            foreign_keys = _foreign_keys(conn, table)
            samples = _sample_rows(conn, table, sample_rows)

            column_lines = []
            for column in columns:
                flags = []
                if column.get("pk"):
                    flags.append("primary key")
                if column.get("notnull"):
                    flags.append("not null")
                flag_text = f" ({', '.join(flags)})" if flags else ""
                column_lines.append(f"- {column['name']} {column['type']}{flag_text}")

            fk_lines = [
                f"- {fk['from']} references {fk['table']}.{fk['to']}"
                for fk in foreign_keys
            ]

            text = "\n".join(
                [
                    f"Table: {table}",
                    "Columns:",
                    *column_lines,
                    "Foreign keys:",
                    *(fk_lines or ["- none"]),
                    "Sample rows:",
                    json.dumps(samples, default=str),
                ]
            )

            chunks.append(
                SchemaChunk(
                    chunk_id=f"schema::{table}",
                    table_name=table,
                    text=text,
                    metadata={"table_name": table, "kind": "schema"},
                )
            )
    return chunks


def render_context(chunks: list[SchemaChunk], *, include_sample_rows: bool = True) -> str:
    if include_sample_rows:
        return "\n\n".join(chunk.text for chunk in chunks)
    return "\n\n".join(chunk.text.partition("\nSample rows:\n")[0] for chunk in chunks)
