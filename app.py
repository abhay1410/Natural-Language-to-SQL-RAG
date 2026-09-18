from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from nl2sql_rag.config import Settings
from nl2sql_rag.embeddings import load_embedding_model
from nl2sql_rag.llm import OllamaClient
from nl2sql_rag.rag import NL2SQLRag
from nl2sql_rag.sample_data import create_sample_database
from nl2sql_rag.schema import build_schema_chunks
from nl2sql_rag.vector_store import load_vector_store


st.set_page_config(page_title="NL to SQL RAG", layout="wide")

settings = Settings.from_env()

st.title("Natural Language to SQL RAG")

with st.sidebar:
    db_path = Path(st.text_input("SQLite database", value=str(settings.db_path)))
    backend = st.selectbox("Vector backend", ["faiss", "chroma", "json"], index=["faiss", "chroma", "json"].index(settings.vector_backend if settings.vector_backend in {"faiss", "chroma", "json"} else "faiss"))
    top_k = st.slider("Schema chunks", min_value=1, max_value=10, value=settings.top_k)
    row_limit = st.slider("Row limit", min_value=10, max_value=500, value=100, step=10)

    if st.button("Create Sample DB", use_container_width=True):
        create_sample_database(db_path)
        st.success("Sample database created.")

    if st.button("Build Index", use_container_width=True):
        embedding_model = load_embedding_model(settings.embedding_model)
        vector_store = load_vector_store(backend, settings.vector_index_path)
        chunks = build_schema_chunks(db_path)
        vector_store.add(chunks, embedding_model.embed([chunk.text for chunk in chunks]))
        st.success(f"Indexed {len(chunks)} schema chunks.")

question = st.text_input("Question", value="Which department has the highest average salary?")

if st.button("Generate SQL", type="primary"):
    embedding_model = load_embedding_model(settings.embedding_model)
    vector_store = load_vector_store(backend, settings.vector_index_path)
    llm_client = OllamaClient(settings.ollama_base_url, settings.ollama_model)
    rag = NL2SQLRag(db_path, embedding_model, vector_store, llm_client, settings.allow_llm_fallback)

    result = rag.ask(question, top_k=top_k, row_limit=row_limit)
    st.code(result.sql, language="sql")
    st.dataframe(result.rows, use_container_width=True)
    st.caption("Retrieved tables: " + ", ".join(chunk.table_name for chunk in result.retrieved_chunks))
