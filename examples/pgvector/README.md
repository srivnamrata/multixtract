# multixtract + pgvector

Extract any document with multixtract, embed the chunks with OpenAI, and store them in PostgreSQL with the pgvector extension for cosine similarity search.

## Prerequisites

PostgreSQL with the `pgvector` extension. The easiest way to get started:

```bash
docker run -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg16
```

Or use any managed Postgres that supports pgvector (Azure Database for PostgreSQL Flexible Server, Supabase, Neon, etc.).

## Install

```bash
pip install "multixtract[pdf,openai]" psycopg2-binary pgvector
```

## Run

```bash
# Ingest (creates the table and index automatically)
OPENAI_API_KEY=sk-... python ingest.py report.pdf

# Ingest and query
OPENAI_API_KEY=sk-... python ingest.py report.pdf --query "What is the revenue?"

# Custom Postgres connection
PGVECTOR_DSN="postgresql://user:pass@host/db" OPENAI_API_KEY=sk-... python ingest.py report.pdf
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | OpenAI API key (required) |
| `PGVECTOR_DSN` | `postgresql://postgres:postgres@localhost/postgres` | PostgreSQL connection string |

## How it works

1. `extract_document()` pulls text, tables, and image metadata from the file.
2. `chunk_document()` produces sliding-window and structured chunks.
3. All chunk texts are batch-embedded with `text-embedding-3-large` (3072 dims).
4. Chunks and vectors are upserted into a `multixtract_chunks` table with an IVFFlat index.
5. At query time, the question is embedded and the top-K nearest chunks are retrieved via `<=>` cosine distance; GPT-4o answers from the retrieved context.
