from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Any


BLOCKED_SQL = re.compile(
    r"\b(attach|alter|create|delete|detach|drop|insert|pragma|reindex|replace|update|vacuum)\b",
    re.IGNORECASE,
)


class UnsafeQueryError(ValueError):
    """Raised when generated SQL is not safe to execute."""


class ManagedConnection:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row

    def __enter__(self) -> sqlite3.Connection:
        self.conn.__enter__()
        return self.conn

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        try:
            return self.conn.__exit__(exc_type, exc_value, traceback)
        finally:
            self.conn.close()


def connect(db_path: Path) -> ManagedConnection:
    return ManagedConnection(db_path)


def validate_read_only_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";")
    if not cleaned:
        raise UnsafeQueryError("SQL is empty.")

    if ";" in cleaned:
        raise UnsafeQueryError("Only one SQL statement is allowed.")

    lowered = cleaned.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        raise UnsafeQueryError("Only SELECT queries are allowed.")

    if BLOCKED_SQL.search(cleaned):
        raise UnsafeQueryError("SQL contains a blocked keyword.")

    return cleaned


def apply_limit(sql: str, limit: int = 100) -> str:
    if re.search(r"\blimit\s+\d+\b", sql, flags=re.IGNORECASE):
        return sql
    return f"{sql} LIMIT {limit}"


def execute_select(db_path: Path, sql: str, limit: int = 100) -> tuple[list[str], list[dict[str, Any]]]:
    safe_sql = apply_limit(validate_read_only_sql(sql), limit=limit)
    with connect(db_path) as conn:
        cursor = conn.execute(safe_sql)
        rows = [dict(row) for row in cursor.fetchall()]
        columns = [description[0] for description in cursor.description or []]
    return columns, rows
