from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nl2sql_rag.config import Settings
from nl2sql_rag.llm import GroqClient, OllamaClient, ProviderError, QueryFeedback, build_sql_client, extract_sql


class ProviderTests(unittest.TestCase):
    def test_defaults_to_ollama(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            client = build_sql_client(Settings.from_env())
        self.assertEqual(client, OllamaClient("http://localhost:11434", "llama3.1:8b"))

    def test_groq_sends_retry_feedback_in_a_chat_request(self) -> None:
        with patch.dict(
            "os.environ",
            {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-key", "GROQ_MODEL": "test-model"},
            clear=True,
        ):
            client = build_sql_client(Settings.from_env())
        response = {"choices": [{"message": {"content": "SELECT 1"}}]}
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as open_url:
            sql = client.generate_sql("Return one", "", feedback=QueryFeedback("SELECT two", "no such column: two"))

        self.assertEqual(sql, "SELECT 1")
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertTrue(request.get_header("User-agent").startswith("nl2sql-rag/"))
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "test-model")
        self.assertIn("SELECT two", payload["messages"][1]["content"])
        self.assertIn("no such column: two", payload["messages"][1]["content"])

    def test_ollama_also_sends_retry_feedback(self) -> None:
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"response":"SELECT 1"}')) as open_url:
            sql = OllamaClient("http://localhost:11434", "test-model").generate_sql(
                "Return one", "", feedback=QueryFeedback("SELECT two", "no such column: two")
            )

        self.assertEqual(sql, "SELECT 1")
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11434/api/generate")
        self.assertIn("no such column: two", json.loads(request.data)["prompt"])

    def test_surfaces_missing_groq_key_and_api_errors(self) -> None:
        with patch("urllib.request.urlopen") as open_url:
            with self.assertRaisesRegex(ProviderError, "GROQ_API_KEY"):
                GroqClient("", "test-model").generate_sql("Return one", "")
            open_url.assert_not_called()

            open_url.side_effect = urllib.error.HTTPError("https://api.groq.com", 429, "Rate limited", {}, None)
            with self.assertRaisesRegex(ProviderError, "Groq returned HTTP 429"):
                GroqClient("test-key", "test-model").generate_sql("Return one", "")

    def test_extraction_only_removes_an_outer_code_fence(self) -> None:
        self.assertEqual(extract_sql("```sql\nSELECT 1;\n```"), "SELECT 1;")
        text = "PRAGMA database_list; SELECT 1"
        self.assertEqual(extract_sql(text), text)


if __name__ == "__main__":
    unittest.main()
