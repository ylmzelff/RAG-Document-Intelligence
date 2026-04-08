import json
from typing import Any

from psycopg import connect
from pgvector.psycopg import register_vector


# ---------------------------------------------------------------------------
# Schema bootstrap
# ---------------------------------------------------------------------------

def ensure_rag_tables(database_url: str, embed_dim: int) -> None:
    """Create pgvector extension and RAG tables if they do not yet exist."""
    # Step 1: create the extension in its own transaction so it is committed
    # before register_vector tries to look up the 'vector' type.
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()

    # Step 2: now that 'vector' exists, register the type and create tables.
    sql = f"""
    CREATE TABLE IF NOT EXISTS documents (
        id          BIGSERIAL PRIMARY KEY,
        user_id     BIGINT    NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        source_name TEXT      NOT NULL,
        content_hash TEXT     NOT NULL,
        size_bytes  INTEGER   NOT NULL,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE UNIQUE INDEX IF NOT EXISTS documents_user_hash_idx
        ON documents (user_id, content_hash);

    CREATE TABLE IF NOT EXISTS chunks (
        id          BIGSERIAL PRIMARY KEY,
        document_id BIGINT    NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        chunk_index INTEGER   NOT NULL,
        chunk_text  TEXT      NOT NULL,
        metadata    JSONB     NOT NULL DEFAULT '{{}}'::jsonb,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS embeddings (
        id         BIGSERIAL PRIMARY KEY,
        chunk_id   BIGINT    NOT NULL REFERENCES chunks(id) ON DELETE CASCADE UNIQUE,
        vector     vector({embed_dim}) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE INDEX IF NOT EXISTS embeddings_vector_idx
        ON embeddings USING hnsw (vector vector_cosine_ops);
    """
    # Add user_id column to existing tables created before multi-tenancy
    migration_sql = """
    ALTER TABLE documents ADD COLUMN IF NOT EXISTS
        user_id BIGINT REFERENCES users(id) ON DELETE CASCADE;
    """
    with connect(database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(migration_sql)
            cur.execute(sql)
        conn.commit()


# ---------------------------------------------------------------------------
# Document CRUD
# ---------------------------------------------------------------------------

def upsert_document(
    database_url: str,
    source_name: str,
    content_hash: str,
    size_bytes: int,
    user_id: int,
) -> int:
    """Insert document or update source_name on hash conflict; return id.

    Also deletes existing chunks (cascades to embeddings) so the document
    can be re-ingested cleanly.
    """
    upsert_sql = """
    INSERT INTO documents (user_id, source_name, content_hash, size_bytes)
    VALUES (%s, %s, %s, %s)
    ON CONFLICT (user_id, content_hash)
        DO UPDATE SET source_name = EXCLUDED.source_name
    RETURNING id;
    """
    delete_chunks_sql = "DELETE FROM chunks WHERE document_id = %s;"

    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(upsert_sql, (user_id, source_name, content_hash, size_bytes))
            doc_id: int = cur.fetchone()[0]
            cur.execute(delete_chunks_sql, (doc_id,))
        conn.commit()
    return doc_id


def save_chunk(
    database_url: str,
    document_id: int,
    chunk_index: int,
    chunk_text: str,
    metadata: dict[str, Any],
) -> int:
    """Insert a chunk row and return its id."""
    sql = """
    INSERT INTO chunks (document_id, chunk_index, chunk_text, metadata)
    VALUES (%s, %s, %s, %s::jsonb)
    RETURNING id;
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (document_id, chunk_index, chunk_text, json.dumps(metadata)))
            chunk_id: int = cur.fetchone()[0]
        conn.commit()
    return chunk_id


def save_embedding(database_url: str, chunk_id: int, vector: list[float]) -> None:
    """Insert or replace the embedding for a chunk."""
    sql = """
    INSERT INTO embeddings (chunk_id, vector)
    VALUES (%s, %s)
    ON CONFLICT (chunk_id) DO UPDATE SET vector = EXCLUDED.vector;
    """
    with connect(database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(sql, (chunk_id, vector))
        conn.commit()


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def search_similar(
    database_url: str,
    query_vector: list[float],
    top_k: int,
    threshold: float,
    user_id: int,
    document_id: int | None = None,
) -> list[dict[str, Any]]:
    """Return the top-k chunks for *user_id* whose cosine similarity meets the threshold.

    When *document_id* is provided the search is scoped to that single document.
    """
    doc_filter = "AND d.id = %s" if document_id is not None else ""
    sql = f"""
    WITH query AS (SELECT %s::vector AS vec)
    SELECT
        c.id          AS chunk_id,
        c.chunk_text,
        c.chunk_index,
        c.metadata,
        d.id          AS document_id,
        d.source_name,
        1 - (e.vector <=> query.vec) AS similarity
    FROM embeddings e
    CROSS JOIN query
    JOIN chunks   c ON c.id = e.chunk_id
    JOIN documents d ON d.id = c.document_id
    WHERE 1 - (e.vector <=> query.vec) >= %s
      AND d.user_id = %s
      {doc_filter}
    ORDER BY e.vector <=> query.vec
    LIMIT %s;
    """
    params: list = [query_vector, threshold, user_id]
    if document_id is not None:
        params.append(document_id)
    params.append(top_k)

    with connect(database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [desc.name for desc in cur.description]
            rows = cur.fetchall()

    return [dict(zip(cols, row)) for row in rows]


# ---------------------------------------------------------------------------
# Document listing & deletion
# ---------------------------------------------------------------------------

def list_documents(database_url: str, user_id: int) -> list[dict]:
    """Return documents belonging to *user_id*, newest first, with chunk counts."""
    sql = """
    SELECT
        d.id,
        d.source_name,
        d.size_bytes,
        d.created_at,
        COUNT(c.id)::int AS chunk_count
    FROM documents d
    LEFT JOIN chunks c ON c.document_id = d.id
    WHERE d.user_id = %s
    GROUP BY d.id
    ORDER BY d.created_at DESC;
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (user_id,))
            cols = [desc.name for desc in cur.description]
            rows = cur.fetchall()
    return [dict(zip(cols, row)) for row in rows]


def get_document_with_stats(database_url: str, document_id: int, user_id: int) -> dict | None:
    """Return a single document owned by *user_id* with its chunk count, or None."""
    sql = """
    SELECT
        d.id,
        d.source_name,
        d.content_hash,
        d.size_bytes,
        d.created_at,
        COUNT(c.id)::int AS chunk_count
    FROM documents d
    LEFT JOIN chunks c ON c.document_id = d.id
    WHERE d.id = %s AND d.user_id = %s
    GROUP BY d.id;
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (document_id, user_id))
            cols = [desc.name for desc in cur.description]
            row = cur.fetchone()
    if row is None:
        return None
    return dict(zip(cols, row))


def delete_document(database_url: str, document_id: int, user_id: int) -> bool:
    """Delete a document owned by *user_id* and all its chunks/embeddings (CASCADE).

    Returns True if the document existed and was deleted, False if not found.
    """
    sql = "DELETE FROM documents WHERE id = %s AND user_id = %s RETURNING id;"
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (document_id, user_id))
            row = cur.fetchone()
        conn.commit()
    return row is not None

