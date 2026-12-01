from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nl2sql_rag.database import UnsafeQueryError, execute_select, validate_read_only_sql


class DatabaseSafetyTests(unittest.TestCase):
    def test_allows_select(self) -> None:
        self.assertEqual(validate_read_only_sql("SELECT * FROM employees;"), "SELECT * FROM employees")

    def test_allows_comments_and_keywords_in_literals(self) -> None:
        sql = "/* DELETE is a comment */ SELECT 'update; attach' AS label; -- trailing comment"
        self.assertEqual(validate_read_only_sql(sql), sql)

    def test_allows_cte_and_compound_select(self) -> None:
        sql = "WITH numbers AS (SELECT 1 AS n) SELECT n FROM numbers UNION ALL SELECT 2"
        self.assertEqual(validate_read_only_sql(sql), sql)

    def test_blocks_mutation(self) -> None:
        with self.assertRaises(UnsafeQueryError):
            validate_read_only_sql("DROP TABLE employees")

    def test_blocks_cte_that_writes(self) -> None:
        with self.assertRaises(UnsafeQueryError):
            validate_read_only_sql("WITH ids AS (SELECT 1 AS id) DELETE FROM employees")

    def test_blocks_multiple_statements(self) -> None:
        for sql in (
            "SELECT * FROM employees; SELECT * FROM customers",
            "SELECT 1; /* comment */ SELECT 2",
        ):
            with self.subTest(sql=sql), self.assertRaises(UnsafeQueryError):
                validate_read_only_sql(sql)

    def test_blocks_non_select_and_unsafe_functions(self) -> None:
        for sql in (
            "ATTACH DATABASE ':memory:' AS example",
            "PRAGMA database_list",
            "SELECT LOAD_EXTENSION('disabled')",
            'SELECT "load_extension"(\'disabled\')',
            "SELECT * FROM pragma_table_info('employees')",
        ):
            with self.subTest(sql=sql), self.assertRaises(UnsafeQueryError):
                validate_read_only_sql(sql)

    def test_sqlite_checks_indirect_function_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fixture.db"
            with sqlite3.connect(db_path) as conn:
                conn.execute("CREATE VIEW blocked AS SELECT load_extension('disabled')")
            conn.close()
            with self.assertRaises(sqlite3.DatabaseError):
                execute_select(db_path, "SELECT * FROM blocked")

    def test_enforces_row_limit_even_with_a_limit_in_the_sql(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fixture.db"
            sqlite3.connect(db_path).close()
            sql = "SELECT 1 AS n UNION ALL SELECT 2 ORDER BY n LIMIT 10; -- two rows"
            self.assertEqual(execute_select(db_path, sql, limit=1), (["n"], [{"n": 1}]))
            self.assertEqual(execute_select(db_path, sql, limit=0), (["n"], []))

    def test_interrupts_queries_that_exceed_the_execution_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fixture.db"
            sqlite3.connect(db_path).close()
            sql = """
                WITH RECURSIVE numbers(n) AS (
                    SELECT 1 UNION ALL SELECT n + 1 FROM numbers WHERE n < 1000
                )
                SELECT SUM(n) FROM numbers
            """
            with patch("nl2sql_rag.database.QUERY_TIMEOUT_SECONDS", 0):
                with self.assertRaisesRegex(sqlite3.OperationalError, "interrupted"):
                    execute_select(db_path, sql)

    def test_query_does_not_create_missing_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "missing.db"
            with self.assertRaises(sqlite3.OperationalError):
                execute_select(db_path, "SELECT 1")
            self.assertFalse(db_path.exists())


if __name__ == "__main__":
    unittest.main()
