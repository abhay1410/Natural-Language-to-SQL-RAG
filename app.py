from __future__ import annotations

import os
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from nl2sql_rag.config import Settings
from nl2sql_rag.csv_tables import MAX_CSV_BYTES, MAX_CSV_FILES, import_csv_tables
from nl2sql_rag.database import UnsafeQueryError, execute_select, quote_identifier
from nl2sql_rag.llm import ProviderError
from nl2sql_rag.rag import QueryFailedError, build_rag
from nl2sql_rag.sample_data import create_sample_database
from nl2sql_rag.schema import list_tables


def temporary_database_settings(settings: Settings, directory: TemporaryDirectory) -> Settings:
    root = Path(directory.name)
    return replace(
        settings,
        db_path=root / "tables.sqlite",
        vector_index_path=root / "index",
        vector_backend="json",
        embedding_model="hash",
    )


@st.cache_resource
def prepare_demo_database() -> TemporaryDirectory:
    directory = TemporaryDirectory(prefix="nl2sql-demo-")
    settings = temporary_database_settings(Settings.from_env(), directory)
    try:
        create_sample_database(settings.db_path)
        build_rag(settings).index_schema()
    except (OSError, ProviderError, sqlite3.Error):
        directory.cleanup()
        raise
    return directory


def browse_tables(db_path: Path, row_limit: int) -> None:
    try:
        tables = list_tables(db_path)
        if not tables:
            st.info("This database has no tables.")
            return
        table = st.selectbox("Table", tables)
        _, rows = execute_select(db_path, f"SELECT * FROM {quote_identifier(table)}", limit=row_limit)
    except (UnsafeQueryError, sqlite3.Error) as exc:
        st.error(f"Could not read tables: {exc}")
        return

    if rows:
        st.dataframe(rows)
    else:
        st.info("This table has no rows.")


st.set_page_config(page_title="NL to SQL RAG", layout="wide")

settings = Settings.from_env()
if os.getenv("NL2SQL_DEMO_MODE") == "true":
    try:
        groq_key = st.secrets.get("GROQ_API_KEY", settings.groq_api_key)
    except st.errors.StreamlitSecretNotFoundError:
        groq_key = settings.groq_api_key
    settings = replace(settings, groq_api_key=groq_key)
    if not os.getenv("SQLITE_DB_PATH"):
        settings = temporary_database_settings(settings, prepare_demo_database())

st.title("Natural Language to SQL RAG")
view = st.radio("View", ["Ask a question", "Browse tables"], horizontal=True, label_visibility="collapsed")

with st.sidebar:
    if settings.llm_provider == "groq":
        st.caption("SQL generation uses Groq.")
    else:
        db_path = Path(st.text_input("SQLite database", value=str(settings.db_path)))
        backends = ["faiss", "chroma", "json"]
        default_backend = settings.vector_backend if settings.vector_backend in backends else "faiss"
        backend = st.selectbox("Vector backend", backends, index=backends.index(default_backend))
        settings = replace(settings, db_path=db_path, vector_backend=backend)

    uploads = st.file_uploader(
        "Upload CSV tables",
        type=["csv"],
        accept_multiple_files=True,
        help="Use one UTF-8 CSV per table, with column names in the first row. Up to 10 files and 5 MiB total.",
    )
    if st.button("Use uploaded tables", disabled=not uploads):
        if len(uploads) > MAX_CSV_FILES or sum(file.size for file in uploads) > MAX_CSV_BYTES:
            st.error("Choose up to 10 CSV files totaling no more than 5 MiB.")
        else:
            directory = TemporaryDirectory(prefix="nl2sql-tables-")
            upload_settings = temporary_database_settings(settings, directory)
            try:
                count = import_csv_tables(upload_settings.db_path, [(file.name, file.getvalue()) for file in uploads])
                build_rag(upload_settings).index_schema()
            except (OSError, ValueError, ProviderError, sqlite3.Error) as exc:
                directory.cleanup()
                st.error(f"Could not import tables: {exc}")
            else:
                previous = st.session_state.get("uploaded_database")
                st.session_state["uploaded_database"] = directory
                if previous is not None:
                    previous.cleanup()
                st.success(f"Imported {count} CSV file{'s' if count != 1 else ''}.")

    uploaded = st.session_state.get("uploaded_database")
    if uploaded is not None and st.button("Use default database"):
        del st.session_state["uploaded_database"]
        uploaded.cleanup()
        uploaded = None

    if uploaded is not None:
        settings = temporary_database_settings(settings, uploaded)
        st.caption("Using your uploaded tables for this session.")
        if settings.llm_provider == "groq":
            st.caption("Groq receives your question, table and column names, and any SQL correction diagnostics.")
    elif settings.llm_provider == "ollama":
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

    if view == "Ask a question":
        top_k = st.slider("Schema chunks", min_value=1, max_value=10, value=settings.top_k)
    row_limit = st.slider("Row limit", min_value=10, max_value=500, value=100, step=10)


if view == "Browse tables":
    browse_tables(settings.db_path, row_limit)
else:
    question = st.text_input("Question", value="Which department has the highest average salary?")

    if st.button("Generate SQL", type="primary"):
        try:
            result = build_rag(settings).ask(question, top_k=top_k, row_limit=row_limit)
        except (ProviderError, QueryFailedError, sqlite3.Error) as exc:
            st.error(f"Query failed: {exc}")
        else:
            st.code(result.sql, language="sql")
            st.dataframe(result.rows)
            st.caption("Retrieved tables: " + ", ".join(chunk.table_name for chunk in result.retrieved_chunks))
