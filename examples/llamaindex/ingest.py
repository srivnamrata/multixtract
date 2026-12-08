"""
multixtract + LlamaIndex
=========================
Extracts a document with multixtract, converts chunks to LlamaIndex Documents,
builds a VectorStoreIndex, and answers questions with a query engine.

Install:
    pip install "multixtract[pdf,openai]" llama-index-core llama-index-llms-openai \
        llama-index-embeddings-openai

Run:
    OPENAI_API_KEY=sk-... python examples/llamaindex/ingest.py report.pdf
    OPENAI_API_KEY=sk-... python examples/llamaindex/ingest.py report.pdf \
        --query "What are the key findings?"
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def build_index(doc_path: str, persist_dir: str = "./llamaindex_storage"):
    from llama_index.core import Document as LIDocument
    from llama_index.core import Settings, VectorStoreIndex
    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI

    from multixtract import chunk_document, extract_document

    api_key = os.environ["OPENAI_API_KEY"]

    Settings.llm = OpenAI(api_key=api_key, model="gpt-4o", temperature=0)
    Settings.embed_model = OpenAIEmbedding(
        api_key=api_key, model="text-embedding-3-large",
    )

    print(f"Extracting: {doc_path}")
    document, _ = extract_document(doc_path)
    base_name = os.path.splitext(os.path.basename(doc_path))[0]
    chunks = chunk_document(
        document,
        base_name=base_name,
        file_path=os.path.abspath(doc_path),
        file_name=os.path.basename(doc_path),
    )
    print(f"  {len(document['pgs'])} pages → {len(chunks)} chunks")

    # Convert multixtract chunks → LlamaIndex Documents
    li_docs = [
        LIDocument(
            text=c["content"],
            metadata={
                "chunk_id":   c["chunk_id"],
                "chunk_type": c["chunk_type"],
                "pg_num":     c["pg_num"],
                "doc_id":     c.get("doc_id", base_name),
                "file_name":  c.get("file_name", ""),
                "file_path":  c.get("file_path", ""),
                "token_cnt":  c["token_cnt"],
            },
        )
        for c in chunks
        if c["content"].strip()
    ]

    index = VectorStoreIndex.from_documents(li_docs)
    index.storage_context.persist(persist_dir=persist_dir)
    print(f"  Index persisted to {persist_dir!r}")
    return index


def query(question: str, persist_dir: str = "./llamaindex_storage") -> None:
    from llama_index.core import Settings, StorageContext, load_index_from_storage
    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI

    api_key = os.environ["OPENAI_API_KEY"]
    Settings.llm = OpenAI(api_key=api_key, model="gpt-4o", temperature=0)
    Settings.embed_model = OpenAIEmbedding(
        api_key=api_key, model="text-embedding-3-large",
    )

    storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
    index = load_index_from_storage(storage_context)
    engine = index.as_query_engine(similarity_top_k=5)
    response = engine.query(question)
    print(f"\nQ: {question}")
    print(f"A: {response}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="multixtract + LlamaIndex: extract, index, and query documents."
    )
    parser.add_argument("doc_path", help="Path to document (PDF, DOCX, PPTX, …)")
    parser.add_argument("--query", "-q", default=None, help="Question to ask after ingestion")
    parser.add_argument("--persist-dir", default="./llamaindex_storage")
    args = parser.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        print("Error: set OPENAI_API_KEY")
        sys.exit(1)

    if not os.path.exists(args.doc_path):
        print(f"File not found: {args.doc_path}")
        sys.exit(1)

    build_index(args.doc_path, args.persist_dir)

    if args.query:
        query(args.query, args.persist_dir)
