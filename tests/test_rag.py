from __future__ import annotations

import tempfile
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nl2sql_rag.embeddings import HashEmbeddingModel
from nl2sql_rag.llm import OllamaClient
from nl2sql_rag.rag import NL2SQLRag
from nl2sql_rag.sample_data import create_sample_database
from nl2sql_rag.vector_store import JsonVectorStore


class RagPipelineTests(unittest.TestCase):
    def test_sample_question_runs_with_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "company.db"
            create_sample_database(db_path)

            rag = NL2SQLRag(
                db_path=db_path,
                embedding_model=HashEmbeddingModel(),
                vector_store=JsonVectorStore(root / "index"),
                llm_client=OllamaClient("http://127.0.0.1:9", "missing", timeout=1),
                allow_llm_fallback=True,
            )
            rag.index_schema()
            result = rag.ask("Which department has the highest average salary?")

            self.assertIn("average_salary", result.columns)
            self.assertEqual(result.rows[0]["department"], "Engineering")


if __name__ == "__main__":
    unittest.main()
