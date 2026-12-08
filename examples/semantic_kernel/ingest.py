"""
multixtract + Semantic Kernel
==============================
Extracts a document with multixtract, adds chunks to a Semantic Kernel
in-memory vector store, and answers questions using SK's built-in RAG pattern.

Install:
    pip install "multixtract[pdf,openai]" semantic-kernel>=1.0

Run:
    OPENAI_API_KEY=sk-... python examples/semantic_kernel/ingest.py report.pdf
    OPENAI_API_KEY=sk-... python examples/semantic_kernel/ingest.py report.pdf \
        --query "What are the key findings?"
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


async def build_and_query(doc_path: str, question: str | None) -> None:
    from semantic_kernel import Kernel
    from semantic_kernel.connectors.ai.open_ai import (
        OpenAIChatCompletion,
        OpenAITextEmbedding,
    )
    from semantic_kernel.core_plugins.text_memory_plugin import TextMemoryPlugin
    from semantic_kernel.memory.semantic_text_memory import SemanticTextMemory
    from semantic_kernel.memory.volatile_memory_store import VolatileMemoryStore

    from multixtract import chunk_document, extract_document

    api_key   = os.environ["OPENAI_API_KEY"]
    base_name = os.path.splitext(os.path.basename(doc_path))[0]
    collection = base_name

    # Build kernel
    kernel = Kernel()
    kernel.add_service(OpenAIChatCompletion(ai_model_id="gpt-4o", api_key=api_key))
    embedding_svc = OpenAITextEmbedding(
        ai_model_id="text-embedding-3-large", api_key=api_key,
    )
    kernel.add_service(embedding_svc)

    memory = SemanticTextMemory(
        storage=VolatileMemoryStore(),
        embeddings_generator=embedding_svc,
    )
    kernel.add_plugin(TextMemoryPlugin(memory), "memory")

    # Extract and chunk
    print(f"Extracting: {doc_path}")
    document, _ = extract_document(doc_path)
    chunks = chunk_document(
        document,
        base_name=base_name,
        file_path=os.path.abspath(doc_path),
        file_name=os.path.basename(doc_path),
    )
    print(f"  {len(document['pgs'])} pages → {len(chunks)} chunks")

    # Store chunks in SK memory
    print("  Embedding and storing chunks …")
    for chunk in chunks:
        if not chunk["content"].strip():
            continue
        await memory.save_information(
            collection=collection,
            id=chunk["chunk_id"],
            text=chunk["content"],
            description=f"pg {chunk['pg_num']} | {chunk['chunk_type']}",
        )
    print(f"  Stored {len(chunks)} chunks in Semantic Kernel memory")

    if not question:
        return

    # Retrieve relevant chunks
    results = await memory.search(collection=collection, query=question, limit=5)
    context = "\n\n".join(r.text for r in results if r.text)

    # Answer with GPT-4o via SK prompt function
    prompt = """
Answer the question using only the context below. If the answer is not in the context,
say "I don't know."

Context:
{{$context}}

Question: {{$question}}
Answer:"""

    fn = kernel.add_function(
        function_name="rag_answer",
        plugin_name="rag",
        prompt=prompt,
    )
    response = await kernel.invoke(
        fn,
        context=context,
        question=question,
    )
    print(f"\nQ: {question}")
    print(f"A: {response}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="multixtract + Semantic Kernel: extract, store, and query documents."
    )
    parser.add_argument("doc_path", help="Path to document (PDF, DOCX, PPTX, …)")
    parser.add_argument("--query", "-q", default=None, help="Question to ask after ingestion")
    args = parser.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        print("Error: set OPENAI_API_KEY")
        sys.exit(1)

    if not os.path.exists(args.doc_path):
        print(f"File not found: {args.doc_path}")
        sys.exit(1)

    asyncio.run(build_and_query(args.doc_path, args.query))
