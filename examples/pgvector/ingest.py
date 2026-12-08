"""
multixtract + pgvector
=======================
Extracts a document with multixtract, embeds chunks with OpenAI, and stores
them in PostgreSQL with the pgvector extension for cosine similarity search.

Install:
    pip install "multixtract[pdf,openai]" psycopg2-binary pgvector

    # PostgreSQL with pgvector:
    #   Docker: docker run -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg16
    #   Cloud:  Azure Database for PostgreSQL (Flexible Server) includes pgvector

Environment variables:
    OPENAI_API_KEY    — OpenAI API key
    PGVECTOR_DSN      — PostgreSQL DSN  (default: postgresql://postgres:postgres@localhost/postgres)

Run:
    python examples/pgvector/ingest.py report.pdf
    python examples/pgvector/ingest.py report.pdf --query "What is the revenue?"
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

_DEFAULT_DSN = "postgresql://postgres:postgres@localhost/postgres"
_EMBED_DIM   = 3072   # text-embedding-3-large


def _get_conn():
    import psycopg2

    dsn = os.environ.get("PGVECTOR_DSN", _DEFAULT_DSN)
    return psycopg2.connect(dsn)


def ensure_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS multixtract_chunks (
                id          SERIAL PRIMARY KEY,
                chunk_id    TEXT UNIQUE NOT NULL,
                doc_id      TEXT,
                file_name   TEXT,
                content     TEXT NOT NULL,
                chunk_type  TEXT,
                pg_num      INTEGER,
                token_cnt   INTEGER,
                embedding   vector({_EMBED_DIM})
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS multixtract_chunks_embedding_idx
            ON multixtract_chunks USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100)
        """)
    conn.commit()


def ingest(doc_path: str) -> None:
    from openai import OpenAI

    from multixtract import chunk_document, extract_document

    api_key = os.environ["OPENAI_API_KEY"]
    client = OpenAI(api_key=api_key)
    base_name = os.path.splitext(os.path.basename(doc_path))[0]

    print(f"Extracting: {doc_path}")
    document, _ = extract_document(doc_path)
    chunks = chunk_document(
        document,
        base_name=base_name,
        file_path=os.path.abspath(doc_path),
        file_name=os.path.basename(doc_path),
    )
    print(f"  {len(document['pgs'])} pages → {len(chunks)} chunks")

    texts = [c["content"] for c in chunks if c["content"].strip()]
    non_empty_chunks = [c for c in chunks if c["content"].strip()]

    # Batch embed (OpenAI supports up to 2048 inputs per call)
    print(f"  Embedding {len(texts)} chunks …")
    response = client.embeddings.create(
        model="text-embedding-3-large",
        input=texts,
        dimensions=_EMBED_DIM,
    )
    vectors = [item.embedding for item in response.data]

    conn = _get_conn()
    ensure_table(conn)

    with conn.cursor() as cur:
        for chunk, vector in zip(non_empty_chunks, vectors):
            cur.execute(
                """
                INSERT INTO multixtract_chunks
                    (chunk_id, doc_id, file_name, content, chunk_type, pg_num, token_cnt, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (chunk_id) DO UPDATE
                    SET content    = EXCLUDED.content,
                        embedding  = EXCLUDED.embedding,
                        token_cnt  = EXCLUDED.token_cnt
                """,
                (
                    chunk["chunk_id"],
                    chunk.get("doc_id", base_name),
                    chunk.get("file_name", ""),
                    chunk["content"],
                    chunk["chunk_type"],
                    chunk["pg_num"],
                    chunk["token_cnt"],
                    str(vector),
                ),
            )
    conn.commit()
    conn.close()
    print(f"  Stored {len(non_empty_chunks)} chunks in pgvector")


def query(question: str, top_k: int = 5) -> None:
    from openai import OpenAI

    api_key = os.environ["OPENAI_API_KEY"]
    client = OpenAI(api_key=api_key)

    # Embed the question
    response = client.embeddings.create(
        model="text-embedding-3-large",
        input=[question],
        dimensions=_EMBED_DIM,
    )
    q_vector = response.data[0].embedding

    # Cosine similarity search
    conn = _get_conn()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT content, pg_num, chunk_type,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM multixtract_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (str(q_vector), str(q_vector), top_k),
        )
        rows = cur.fetchall()
    conn.close()

    context = "\n\n".join(r[0] for r in rows)

    # Answer with GPT-4o
    chat = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Answer based on the context provided."},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    print(f"\nQ: {question}")
    print(f"A: {chat.choices[0].message.content}")
    print(f"\nTop {len(rows)} chunks (similarity):")
    for content, pg_num, chunk_type, sim in rows:
        preview = content[:80].replace("\n", " ")
        print(f"  [{chunk_type} p{pg_num}] ({sim:.3f}) {preview}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="multixtract + pgvector: extract, embed, and query documents."
    )
    parser.add_argument("doc_path", help="Path to document (PDF, DOCX, PPTX, …)")
    parser.add_argument("--query", "-q", default=None, help="Question to ask after ingestion")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        print("Error: set OPENAI_API_KEY")
        sys.exit(1)

    if not os.path.exists(args.doc_path):
        print(f"File not found: {args.doc_path}")
        sys.exit(1)

    ingest(args.doc_path)

    if args.query:
        query(args.query, args.top_k)
