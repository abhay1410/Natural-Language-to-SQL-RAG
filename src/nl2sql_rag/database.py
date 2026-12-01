from __future__ import annotations

import sqlite3
from pathlib import Path
from time import monotonic
from types import TracebackType
from typing import Any

from sqlglot import exp, parse
from sqlglot.errors import ParseError, TokenError


BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "fts3_tokenizer"}
READ_ONLY_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE}
QUERY_TIMEOUT_SECONDS = 5


class UnsafeQueryError(ValueError):
    """Raised when generated SQL is not safe to execute."""


class ManagedConnection:
    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        if read_only:
            db_uri = f"{db_path.resolve().as_uri()}?mode=ro"
            self.conn = sqlite3.connect(db_uri, uri=True)
        else:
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


def connect(db_path: Path, *, read_only: bool = False) -> ManagedConnection:
    return ManagedConnection(db_path, read_only=read_only)


def quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _blocked_function(name: str) -> bool:
    name = name.lower()
    return name in BLOCKED_FUNCTIONS or name.startswith("pragma_")


def validate_read_only_sql(sql: str) -> str:
    cleaned = sql.strip()
    if not cleaned:
        raise UnsafeQueryError("SQL is empty.")

    try:
        # SQLGlot can represent a comment after the final terminator as a Semicolon node.
        statements = [node for node in parse(cleaned, read="sqlite") if not isinstance(node, exp.Semicolon)]
    except (ParseError, TokenError) as exc:
        raise UnsafeQueryError(f"Could not parse SQLite SQL: {str(exc).splitlines()[0]}") from exc
    except RecursionError as exc:
        raise UnsafeQueryError("SQL is too deeply nested.") from exc

    if len(statements) != 1:
        raise UnsafeQueryError("Only one SQL statement is allowed.")

    statement = statements[0]
    if not isinstance(statement, (exp.Select, exp.SetOperation)) or statement.find(
        exp.DDL, exp.DML, exp.Command, exp.Into
    ):
        raise UnsafeQueryError("Only SELECT queries are allowed.")

    for function in statement.find_all(exp.Anonymous):
        if _blocked_function(function.name):
            raise UnsafeQueryError(f"Function {function.name} is not allowed.")

    return cleaned.removesuffix(";").rstrip()


def _authorize_read_only(
    action: int, _arg1: str | None, arg2: str | None, _database: str | None, _source: str | None
) -> int:
    if action in READ_ONLY_ACTIONS or (
        action == sqlite3.SQLITE_FUNCTION and arg2 is not None and not _blocked_function(arg2)
    ):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute_select(db_path: Path, sql: str, limit: int = 100) -> tuple[list[str], list[dict[str, Any]]]:
    if limit < 0:
        raise ValueError("Row limit must be zero or greater.")

    safe_sql = validate_read_only_sql(sql)
    with connect(db_path, read_only=True) as conn:
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.set_authorizer(_authorize_read_only)
        deadline = monotonic() + QUERY_TIMEOUT_SECONDS
        conn.set_progress_handler(lambda: int(monotonic() >= deadline), 1000)
        cursor = conn.execute(safe_sql)
        columns = [description[0] for description in cursor.description or []]
        rows = [dict(row) for row in cursor.fetchmany(limit)] if limit else []
    return columns, rows
