from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from . import __version__
from .config import Settings


SYSTEM_PROMPT = """You are an expert SQLite analyst.
Generate exactly one read-only SQLite SELECT statement for the user's question.
Use only the schema context provided. A WITH clause may precede the SELECT.
Return SQL only, with no markdown and no explanation."""


class ProviderError(RuntimeError):
    """The selected provider could not generate a model response."""


@dataclass(frozen=True)
class QueryFeedback:
    sql: str
    error: str


class SQLClient(Protocol):
    def generate_sql(
        self, question: str, schema_context: str, *, feedback: QueryFeedback | None = None
    ) -> str: ...


def _question_prompt(question: str, schema_context: str, feedback: QueryFeedback | None) -> str:
    prompt = f"Schema context:\n{schema_context}\n\nQuestion: {question}"
    if feedback is not None:
        prompt += (
            "\n\nThe previous query failed. Use this diagnostic to correct it "
            "and return one complete replacement SELECT statement.\n"
            + json.dumps({"previous_sql": feedback.sql, "error": feedback.error})
        )
    return prompt


def _post_json(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int, provider: str
) -> Any:
    request = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise ProviderError(f"{provider} returned HTTP {exc.code}.") from exc
    except OSError as exc:
        raise ProviderError(f"Could not reach {provider} or the request timed out.") from exc
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ProviderError(f"{provider} returned an invalid JSON response.") from exc


@dataclass(frozen=True)
class OllamaClient:
    base_url: str
    model: str
    timeout: int = 60

    def generate_sql(
        self, question: str, schema_context: str, *, feedback: QueryFeedback | None = None
    ) -> str:
        prompt = _question_prompt(question, schema_context, feedback)
        body = _post_json(
            f"{self.base_url.rstrip('/')}/api/generate",
            {
                "model": self.model,
                "prompt": f"{SYSTEM_PROMPT}\n\n{prompt}\n\nSQL:",
                "stream": False,
                "options": {"temperature": 0.0},
            },
            {},
            self.timeout,
            "Ollama",
        )
        if not isinstance(body, dict) or not isinstance(body.get("response"), str):
            raise ProviderError("Ollama response did not contain model text.")
        return body["response"].strip()


@dataclass(frozen=True)
class GroqClient:
    api_key: str = field(repr=False)
    model: str
    timeout: int = 30

    def generate_sql(
        self, question: str, schema_context: str, *, feedback: QueryFeedback | None = None
    ) -> str:
        if not self.api_key:
            raise ProviderError("Set GROQ_API_KEY in the application environment to use Groq.")

        body = _post_json(
            "https://api.groq.com/openai/v1/chat/completions",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _question_prompt(question, schema_context, feedback)},
                ],
                "temperature": 0.0,
                "max_completion_tokens": 4096,
            },
            {"Authorization": f"Bearer {self.api_key}", "User-Agent": f"nl2sql-rag/{__version__}"},
            self.timeout,
            "Groq",
        )
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError("Groq response did not contain model text.") from None
        if not isinstance(content, str):
            raise ProviderError("Groq response did not contain model text.")
        return content.strip()


def build_sql_client(settings: Settings) -> SQLClient:
    if settings.llm_provider == "ollama":
        return OllamaClient(settings.ollama_base_url, settings.ollama_model)
    if settings.llm_provider == "groq":
        return GroqClient(settings.groq_api_key, settings.groq_model)
    raise ProviderError("Set LLM_PROVIDER to ollama or groq.")


def extract_sql(text: str) -> str:
    cleaned = text.strip()
    fenced = re.fullmatch(
        r"```(?:sql|sqlite)?[ \t]*\r?\n(.*?)\r?\n?[ \t]*```",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return fenced.group(1).strip() if fenced else cleaned
