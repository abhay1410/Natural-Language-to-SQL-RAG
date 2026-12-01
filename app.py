from __future__ import annotations

import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from nl2sql_rag.config import Settings
from nl2sql_rag.llm import ProviderError
from nl2sql_rag.rag import QueryFailedError, build_rag
from nl2sql_rag.sample_data import create_sample_database


st.set_page_config(page_title="NL to SQL RAG", layout="wide")

settings = Settings.from_env()

st.title("Natural Language to SQL RAG")

with st.sidebar:
    if settings.llm_provider == "groq":
        st.caption("SQL generation uses Groq.")
    else:
        db_path = Path(st.text_input("SQLite database", value=str(settings.db_path)))
        backends = ["faiss", "chroma", "json"]
        default_backend = settings.vector_backend if settings.vector_backend in backends else "faiss"
        backend = st.selectbox("Vector backend", backends, index=backends.index(default_backend))
        settings = replace(settings, db_path=db_path, vector_backend=backend)

    top_k = st.slider("Schema chunks", min_value=1, max_value=10, value=settings.top_k)
    row_limit = st.slider("Row limit", min_value=10, max_value=500, value=100, step=10)

    if settings.llm_provider == "ollama":
        if st.button("Create Sample DB", use_container_width=True):
            create_sample_database(settings.db_path)
            st.success("Sample database created.")

        if st.button("Build Index", use_container_width=True):
            try:
                count = build_rag(settings).index_schema()
            except sqlite3.Error as exc:
                st.error(f"Could not build index: {exc}")
            else:
                st.success(f"Indexed {count} schema chunks.")

question = st.text_input("Question", value="Which department has the highest average salary?")

if st.button("Generate SQL", type="primary"):
    try:
        result = build_rag(settings).ask(question, top_k=top_k, row_limit=row_limit)
    except (ProviderError, QueryFailedError, sqlite3.Error) as exc:
        st.error(f"Query failed: {exc}")
    else:
        st.code(result.sql, language="sql")
        st.dataframe(result.rows, use_container_width=True)
        st.caption("Retrieved tables: " + ", ".join(chunk.table_name for chunk in result.retrieved_chunks))
