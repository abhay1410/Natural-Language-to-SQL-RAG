from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nl2sql_rag.database import UnsafeQueryError, validate_read_only_sql


class DatabaseSafetyTests(unittest.TestCase):
    def test_allows_select(self) -> None:
        self.assertEqual(validate_read_only_sql("SELECT * FROM employees;"), "SELECT * FROM employees")

    def test_blocks_mutation(self) -> None:
        with self.assertRaises(UnsafeQueryError):
            validate_read_only_sql("DROP TABLE employees")

    def test_blocks_multiple_statements(self) -> None:
        with self.assertRaises(UnsafeQueryError):
            validate_read_only_sql("SELECT * FROM employees; SELECT * FROM customers")


if __name__ == "__main__":
    unittest.main()
