# Natural Language to SQL RAG

A local Retrieval-Augmented Generation pipeline that converts natural language questions into SQL for a SQLite database.

The project indexes database schema with sentence-transformer embeddings, retrieves relevant table context with FAISS or Chroma, and asks a local Ollama model to generate SQL. It includes a safe fallback mode so the demo still works without external services.

## Features

- SQLite schema introspection with table, column, key, and sample-row context
- Embeddings via `sentence-transformers`, with a deterministic fallback for quick local demos
- Vector retrieval with FAISS, Chroma, or a built-in JSON vector store
- Local LLM generation through Ollama
- SQL extraction, read-only validation, execution, and tabular output
- Sample company database for demos and testing
- CLI and optional Streamlit UI

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

python -m nl2sql_rag.cli init-db
python -m nl2sql_rag.cli index
python -m nl2sql_rag.cli ask "Which department has the highest average salary?"
```

If `sentence-transformers`, FAISS, Chroma, or Ollama are not available, the CLI still runs with local fallbacks for the sample database.

## Ollama

Install Ollama and pull a code-capable model:

```powershell
ollama pull llama3.1:8b
```

Then run:

```powershell
$env:OLLAMA_MODEL="llama3.1:8b"
python -m nl2sql_rag.cli ask "List the top 5 employees by salary"
```

## Chroma Backend

Use Chroma instead of FAISS/JSON:

```powershell
$env:VECTOR_BACKEND="chroma"
python -m nl2sql_rag.cli index
python -m nl2sql_rag.cli ask "Show revenue by region"
```

## Project Layout

```text
src/nl2sql_rag/
  cli.py           Command line entry point
  config.py        Runtime settings
  database.py      SQLite helpers and query safety
  embeddings.py    Sentence-transformer and fallback embeddings
  llm.py           Ollama client and demo SQL fallback
  rag.py           End-to-end NL to SQL chain
  sample_data.py   Demo database creation
  schema.py        Schema chunk generation
  vector_store.py  FAISS, Chroma, and JSON vector stores
app.py             Optional Streamlit UI
tests/             Unit tests
```

## Example Questions

- `Which department has the highest average salary?`
- `List the top 5 employees by salary`
- `Show revenue by region`
- `How many employees work in Engineering?`
- `What are the latest orders with customer names?`

## Safety Notes

The generated SQL is validated before execution. Only a single read-only `SELECT` or `WITH` query is allowed, and dangerous keywords such as `DROP`, `DELETE`, `INSERT`, `UPDATE`, and `ALTER` are blocked.
