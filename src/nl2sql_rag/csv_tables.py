from __future__ import annotations

import csv
import io
import math
import re
import sqlite3
from pathlib import Path
from typing import Iterator

from .database import connect, quote_identifier


MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_FILES = 10
INTEGER = re.compile(r"[+-]?(?:0|[1-9][0-9]*)")
NUMBER = re.compile(r"[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?|[+-]?\.[0-9]+(?:[eE][+-]?[0-9]+)?")


def _identifier(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or any(ord(character) < 32 for character in cleaned):
        raise ValueError("Table and column names must be nonempty and contain no control characters.")
    return cleaned


def _is_numeric(value: str) -> bool:
    value = value.strip()
    if INTEGER.fullmatch(value):
        return len(value.lstrip("+-")) <= 19 and -(2**63) <= int(value) < 2**63
    return bool(NUMBER.fullmatch(value)) and math.isfinite(float(value))


def _rows(reader: csv.reader, width: int) -> Iterator[list[str]]:
    for row in reader:
        if not row:
            continue
        if len(row) != width:
            raise ValueError(f"CSV row ending on line {reader.line_num} has {len(row)} values. Expected {width}.")
        yield row


def _import_table(conn: sqlite3.Connection, table: str, text: str) -> None:
    with io.StringIO(text, newline="") as source:
        reader = csv.reader(source, strict=True)
        columns = [_identifier(column) for column in next(reader, [])]
        if not columns:
            raise ValueError("The first row must contain column names.")
        if len({column.casefold() for column in columns}) != len(columns):
            raise ValueError("Column names must be unique.")

        affinities = ["NUMERIC"] * len(columns)
        for row in _rows(reader, len(columns)):
            for index, value in enumerate(row):
                if value and affinities[index] == "NUMERIC" and not _is_numeric(value):
                    affinities[index] = "TEXT"

        definitions = ", ".join(
            f"{quote_identifier(column)} {affinity}" for column, affinity in zip(columns, affinities)
        )
        target = quote_identifier(table)
        conn.execute(f"CREATE TABLE {target} ({definitions})")

        source.seek(0)
        reader = csv.reader(source, strict=True)
        next(reader)
        parameters = ", ".join("?" for _ in columns)
        conn.executemany(
            f"INSERT INTO {target} VALUES ({parameters})",
            ([value or None for value in row] for row in _rows(reader, len(columns))),
        )


def import_csv_tables(db_path: Path, files: list[tuple[str, bytes]]) -> int:
    """Import one UTF-8 CSV per table as a single SQLite transaction."""
    if not 1 <= len(files) <= MAX_CSV_FILES:
        raise ValueError(f"Choose between 1 and {MAX_CSV_FILES} CSV files.")
    if sum(len(content) for _, content in files) > MAX_CSV_BYTES:
        raise ValueError("CSV files must total 5 MiB or less.")

    seen = set()
    with connect(db_path) as conn:
        conn.execute("BEGIN")
        for name, content in files:
            try:
                table = _identifier(Path(name).stem)
                if table.casefold().startswith("sqlite_"):
                    raise ValueError("Table names starting with sqlite_ are reserved.")
                if table.casefold() in seen:
                    raise ValueError("CSV filenames must produce distinct table names.")
                _import_table(conn, table, content.decode("utf-8-sig"))
                seen.add(table.casefold())
            except UnicodeDecodeError as exc:
                raise ValueError(f"{name} must use UTF-8 encoding.") from exc
            except (ValueError, csv.Error) as exc:
                raise ValueError(f"{name}: {exc}") from exc
    return len(seen)
