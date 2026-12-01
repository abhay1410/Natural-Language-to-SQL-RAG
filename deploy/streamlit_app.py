from __future__ import annotations

import os
import runpy
from pathlib import Path


os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("EMBEDDING_MODEL", "hash")
os.environ.setdefault("VECTOR_BACKEND", "json")
os.environ.setdefault("NL2SQL_DEMO_MODE", "true")

app_path = Path(__file__).resolve().parents[1] / "app.py"
runpy.run_path(str(app_path), run_name="__main__")
