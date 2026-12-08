# multixtract + LlamaIndex

Extract any document with multixtract, build a LlamaIndex `VectorStoreIndex`, and query it with a natural language question.

## Install

```bash
pip install "multixtract[pdf,openai]" llama-index-core llama-index-llms-openai llama-index-embeddings-openai
```

## Run

```bash
# Ingest a document
OPENAI_API_KEY=sk-... python ingest.py report.pdf

# Ingest and query in one step
OPENAI_API_KEY=sk-... python ingest.py report.pdf --query "What are the key findings?"
```

## How it works

1. `extract_document()` pulls text, tables, and image metadata from the file.
2. `chunk_document()` produces sliding-window text chunks and per-table/image chunks.
3. Each chunk becomes a `llama_index.core.Document` with chunk metadata preserved.
4. LlamaIndex embeds and indexes the documents into a `VectorStoreIndex` (persisted locally).
5. `index.as_query_engine()` retrieves the top-5 relevant chunks and answers with GPT-4o.

The index is persisted to `./llamaindex_storage` and reloaded on subsequent `--query` calls.
