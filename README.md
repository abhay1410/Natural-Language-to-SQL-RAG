# Natural Language to SQL RAG

A local-first Retrieval-Augmented Generation pipeline that turns natural language questions into SQLite queries. Ollama runs the model locally by default. A hosted demo can opt into Groq for SQL generation while running schema retrieval and SQLite queries on the application server.

[Open the Streamlit demo](https://abhay1410-nl-to-sql.streamlit.app/)

## Features

- SQLite schema introspection with columns, keys, and local sample-row context
- Sentence-transformer embeddings or lightweight hash embeddings
- FAISS, Chroma, and JSON vector stores
- SQL generation with Ollama or Groq and up to two automatic corrections
- Structured read-only SQL validation and bounded SQLite execution
- A sample company database, CLI, and Streamlit UI with a table browser and CSV imports

## Run locally with Ollama

Install and start Ollama, then run the following in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

ollama pull llama3.1:8b
python -m nl2sql_rag.cli init-db
python -m nl2sql_rag.cli index
python -m nl2sql_rag.cli ask "Which department has the highest average salary?"

streamlit run app.py
```

Use `OLLAMA_BASE_URL` and `OLLAMA_MODEL` to override the local server and model. To use Chroma, set `VECTOR_BACKEND=chroma` in the process environment and rebuild the index.

## Configure a hosted demo with Groq

Install the lightweight demo dependencies with `pip install -e . streamlit`. Set these values in the host's application environment. Store `GROQ_API_KEY` as a server-side secret.

| Environment variable | Value |
| --- | --- |
| `LLM_PROVIDER` | `groq` |
| `GROQ_API_KEY` | Your Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` by default |
| `EMBEDDING_MODEL` | `hash` |
| `VECTOR_BACKEND` | `json` |
| `SQLITE_DB_PATH` | Optional path to the server's demo database |
| `VECTOR_INDEX_PATH` | Optional path for the server's vector index |

Initialize the bundled sample database and index once on the host, then start Streamlit. `init-db` resets the sample tables at the configured path, so point it at a dedicated demo database.

```sh
python -m nl2sql_rag.cli init-db
python -m nl2sql_rag.cli index
streamlit run app.py --server.address 0.0.0.0
```

The Groq UI uses the server-configured database. Groq receives the question, relevant schema definitions, and SQL errors and previous SQL when a correction is needed. Sample rows and query results stay on the application server. Use the synthetic company data for a public demo. See the [Groq Chat Completions API](https://console.groq.com/docs/api-reference).

On [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), select `deploy/streamlit_app.py` as the entrypoint. It uses the deployment-specific requirements and creates the sample database on startup. Set `GROQ_API_KEY` in Advanced settings under Secrets to enable question-to-SQL generation. Table browsing and CSV imports work without the key.

## Browse or upload tables

Choose **Browse tables** to preview rows in the active database. To query your own data, upload one UTF-8 CSV file per table from the sidebar and select **Use uploaded tables**. Put the column names in the first row. The filename without its extension becomes the table name. You can upload up to 10 files totaling 5 MiB.

The app creates a separate SQLite database and index for your session. Both **Browse tables** and **Ask a question** use that database. Select **Use default database** to remove the uploaded tables and return to the original dataset.

## Query execution

SQLGlot parses generated SQL in the SQLite dialect. A single SELECT is allowed, including SELECTs with CTEs or UNIONs. SQLite executes it over a read-only connection with an authorizer that permits reads and blocks file and extension functions. Results are capped at the requested row limit, and SQLite interrupts queries that exceed the five-second execution budget at its next progress check.

When validation or execution rejects a generated query, the app sends the failed SQL and diagnostic back to the selected model for a replacement. Each replacement goes through the same checks. If all three attempts fail, the app shows the last diagnostic. Provider and network failures are surfaced immediately.

## Project layout

```text
src/nl2sql_rag/
  cli.py           Command line entry point
  config.py        Runtime settings
  csv_tables.py    CSV imports into SQLite
  database.py      SQLite helpers and query safety
  embeddings.py    Sentence-transformer and hash embeddings
  llm.py           Ollama and Groq clients
  rag.py           Schema retrieval, SQL generation, and retries
  sample_data.py   Sample database creation
  schema.py        Schema chunk generation
  vector_store.py  FAISS, Chroma, and JSON vector stores
app.py             Optional Streamlit UI
tests/             Unit tests
```

## Example questions

- Which department has the highest average salary?
- List the top five employees by salary.
- Show revenue by region.
- How many employees work in Engineering?
- What are the latest orders with customer names?

## Tests

```sh
python -m unittest discover -s tests -v
```

The suite uses a temporary company database and simulated model responses, so it can run without an Ollama server or Groq credentials.
