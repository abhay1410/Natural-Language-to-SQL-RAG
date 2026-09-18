from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    db_path: Path = PROJECT_ROOT / "data" / "company.db"
    vector_backend: str = "faiss"
    vector_index_path: Path = PROJECT_ROOT / "data" / "vector_index"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    top_k: int = 4
    allow_llm_fallback: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            db_path=Path(os.getenv("SQLITE_DB_PATH", cls.db_path.as_posix())),
            vector_backend=os.getenv("VECTOR_BACKEND", cls.vector_backend).lower(),
            vector_index_path=Path(os.getenv("VECTOR_INDEX_PATH", cls.vector_index_path.as_posix())),
            embedding_model=os.getenv("EMBEDDING_MODEL", cls.embedding_model),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", cls.ollama_base_url),
            ollama_model=os.getenv("OLLAMA_MODEL", cls.ollama_model),
            top_k=int(os.getenv("TOP_K", str(cls.top_k))),
            allow_llm_fallback=os.getenv("ALLOW_LLM_FALLBACK", "true").lower() != "false",
        )
