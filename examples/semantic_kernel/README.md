# multixtract + Semantic Kernel

Extract any document with multixtract, store chunks in a Semantic Kernel in-memory vector store, and answer questions using SK's prompt function RAG pattern.

## Install

```bash
pip install "multixtract[pdf,openai]" semantic-kernel>=1.0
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
2. `chunk_document()` produces sliding-window and structured chunks.
3. Each chunk is saved to a Semantic Kernel `VolatileMemoryStore` (in-memory vector store) via `memory.save_information()` — SK handles embedding automatically.
4. At query time, `memory.search()` retrieves the top-5 relevant chunks.
5. A SK prompt function sends the retrieved context and question to GPT-4o for a grounded answer.

## Notes

- The `VolatileMemoryStore` is in-memory only — data is lost when the process exits. For persistence, replace it with a SK connector backed by Azure AI Search, Chroma, Qdrant, or another supported store.
- The example uses `asyncio.run()` because Semantic Kernel's memory API is fully async.
