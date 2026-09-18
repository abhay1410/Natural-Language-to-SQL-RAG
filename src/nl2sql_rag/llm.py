from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass


SYSTEM_PROMPT = """You are an expert SQLite analyst.
Generate exactly one read-only SQLite query for the user's question.
Use only the schema context provided.
Return SQL only, with no markdown and no explanation.
Do not write INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, or VACUUM."""


@dataclass(frozen=True)
class OllamaClient:
    base_url: str
    model: str
    timeout: int = 60

    def generate_sql(self, question: str, schema_context: str) -> str:
        prompt = f"{SYSTEM_PROMPT}\n\nSchema context:\n{schema_context}\n\nQuestion: {question}\nSQL:"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0},
        }
        request = urllib.request.Request(
            url=f"{self.base_url.rstrip('/')}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return str(body.get("response", "")).strip()


def generate_sql_with_fallback(client: OllamaClient, question: str, schema_context: str, allow_fallback: bool) -> str:
    try:
        return client.generate_sql(question, schema_context)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        if not allow_fallback:
            raise
        return fallback_sql(question)


def extract_sql(text: str) -> str:
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1).strip()

    match = re.search(r"\b(with|select)\b.*", text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(0).strip() if match else text.strip()


def fallback_sql(question: str) -> str:
    q = question.lower()

    if "highest average salary" in q or ("average salary" in q and "department" in q):
        return """
        SELECT d.name AS department, ROUND(AVG(e.salary), 2) AS average_salary
        FROM employees e
        JOIN departments d ON d.id = e.department_id
        GROUP BY d.id, d.name
        ORDER BY average_salary DESC
        LIMIT 1
        """

    if "top" in q and "salary" in q:
        return """
        SELECT e.name, d.name AS department, e.salary
        FROM employees e
        JOIN departments d ON d.id = e.department_id
        ORDER BY e.salary DESC
        LIMIT 5
        """

    if "revenue" in q and "region" in q:
        return """
        SELECT c.region, ROUND(SUM(o.total_amount), 2) AS revenue
        FROM orders o
        JOIN customers c ON c.id = o.customer_id
        GROUP BY c.region
        ORDER BY revenue DESC
        """

    if "engineering" in q and ("how many" in q or "count" in q):
        return """
        SELECT COUNT(*) AS employee_count
        FROM employees e
        JOIN departments d ON d.id = e.department_id
        WHERE LOWER(d.name) = 'engineering'
        """

    if "latest orders" in q or "recent orders" in q:
        return """
        SELECT o.id, o.order_date, c.name AS customer, o.total_amount, o.status
        FROM orders o
        JOIN customers c ON c.id = o.customer_id
        ORDER BY o.order_date DESC
        LIMIT 10
        """

    return """
    SELECT name
    FROM sqlite_master
    WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
    ORDER BY name
    """
