from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nl2sql_rag.embeddings import HashEmbeddingModel
from nl2sql_rag.llm import ProviderError, SQLClient
from nl2sql_rag.rag import NL2SQLRag, QueryFailedError
from nl2sql_rag.sample_data import create_sample_database
from nl2sql_rag.vector_store import JsonVectorStore


class RagPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.db_path = root / "company.db"
        create_sample_database(self.db_path)
        self.client = Mock(spec=SQLClient)
        self.rag = NL2SQLRag(
            db_path=self.db_path,
            embedding_model=HashEmbeddingModel(),
            vector_store=JsonVectorStore(root / "index"),
            llm_client=self.client,
        )
        self.rag.index_schema()

    def test_repairs_validation_and_execution_failures(self) -> None:
        invalid_sql = "SELECT 1; SELECT 2"
        unknown_column_sql = "SELECT employee_count FROM employees"
        corrected_sql = "SELECT COUNT(*) AS employee_count FROM employees"
        self.client.generate_sql.side_effect = [invalid_sql, unknown_column_sql, corrected_sql]

        result = self.rag.ask("How many employees are there?")
        self.assertEqual(result.sql, corrected_sql)
        self.assertEqual(result.rows, [{"employee_count": 8}])
        calls = self.client.generate_sql.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertIsNone(calls[0].kwargs["feedback"])
        self.assertEqual(calls[1].kwargs["feedback"].sql, invalid_sql)
        self.assertIn("one SQL statement", calls[1].kwargs["feedback"].error)
        self.assertEqual(calls[2].kwargs["feedback"].sql, unknown_column_sql)
        self.assertIn("no such column", calls[2].kwargs["feedback"].error)
        self.assertEqual(calls[0].args, calls[2].args)

    def test_stops_after_two_repairs(self) -> None:
        self.client.generate_sql.return_value = "SELECT missing FROM employees"

        with self.assertRaisesRegex(QueryFailedError, "after 3 attempts.*no such column"):
            self.rag.ask("How many employees are there?")
        self.assertEqual(self.client.generate_sql.call_count, 3)

    def test_provider_failure_is_surfaced_immediately(self) -> None:
        self.client.generate_sql.side_effect = ProviderError("Ollama is unavailable.")

        with self.assertRaisesRegex(ProviderError, "Ollama is unavailable"):
            self.rag.ask("Which department has the highest average salary?")
        self.client.generate_sql.assert_called_once()

    def test_hosted_prompt_omits_sample_rows_from_a_saved_index(self) -> None:
        self.rag.include_sample_rows = False
        self.client.generate_sql.return_value = "SELECT COUNT(*) FROM employees"
        self.rag.ask("How many employees are there?", top_k=6)

        _, schema_context = self.client.generate_sql.call_args.args
        self.assertIn("Table: employees", schema_context)
        self.assertIn("department_id references departments.id", schema_context)
        self.assertNotIn("Sample rows:", schema_context)
        self.assertNotIn("Aarav Mehta", schema_context)


if __name__ == "__main__":
    unittest.main()
