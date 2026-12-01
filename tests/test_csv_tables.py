from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nl2sql_rag.csv_tables import import_csv_tables
from nl2sql_rag.database import execute_select, quote_identifier
from nl2sql_rag.schema import build_schema_chunks, list_tables


class CsvTableTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_path = Path(tmp.name) / "tables.sqlite"

    def test_imports_joinable_tables_with_numeric_and_text_columns(self) -> None:
        self.assertEqual(
            import_csv_tables(
                self.db_path,
                [
                    ("Sales.csv", b"item,units,postal\n1,2,01234\n2,10,54321\n"),
                    ("Item names.csv", b"id,name\n1,Pen\n2,Paper\n"),
                ],
            ),
            2,
        )
        self.assertEqual(list_tables(self.db_path), ["Item names", "Sales"])
        _, rows = execute_select(
            self.db_path,
            'SELECT i.name, s.units, s.postal FROM Sales s JOIN "Item names" i ON s.item = i.id ORDER BY s.units',
        )
        self.assertEqual(rows, [
            {"name": "Pen", "units": 2, "postal": "01234"},
            {"name": "Paper", "units": 10, "postal": "54321"},
        ])

    def test_escaped_identifiers_work_in_the_browser_and_schema(self) -> None:
        name = 'Product "sales"'
        import_csv_tables(self.db_path, [(f"{name}.csv", b'"Unit ""price"""\n12.5\n')])
        _, rows = execute_select(self.db_path, f"SELECT * FROM {quote_identifier(name)}")
        self.assertEqual(rows, [{'Unit "price"': 12.5}])
        self.assertEqual(build_schema_chunks(self.db_path)[0].table_name, name)

    def test_rejects_bad_file_without_leaving_a_partial_import(self) -> None:
        with self.assertRaisesRegex(ValueError, "Bad.csv.*Expected 2"):
            import_csv_tables(
                self.db_path,
                [("Good.csv", b"id\n1\n"), ("Bad.csv", b"id,name\n1\n")],
            )
        self.assertEqual(list_tables(self.db_path), [])

    def test_rejects_duplicate_names_and_non_utf8_input(self) -> None:
        for files, message in (
            ([("A.csv", b"ID,id\n1,2\n")], "Column names must be unique"),
            ([("A.csv", b"id\n1\n"), ("a.csv", b"id\n2\n")], "distinct table names"),
            ([("A.csv", b"id\n\xff")], "must use UTF-8"),
        ):
            with self.subTest(files=files), self.assertRaisesRegex(ValueError, message):
                import_csv_tables(self.db_path, files)


if __name__ == "__main__":
    unittest.main()
