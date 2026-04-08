import hashlib
from typing import Any

from app.providers.base import EmbeddingProvider
from app.rag import storage as rag_storage
from app.rag.chunker import chunk_text
from app.tracing.storage import add_span, utcnow


async def ingest_document(
    *,
    database_url: str,
    source_name: str,
    content: str,
    embed_provider: EmbeddingProvider,
    trace_id: str | None,
    chunk_size: int,
    overlap: int,
    user_id: int,
) -> dict[str, Any]:
    """Full ingestion pipeline: save → chunk → embed → persist.

    Returns a dict with ``document_id`` and ``chunk_count``.
    Raises ValueError when the content produces no usable chunks.
    """
    content_hash = hashlib.sha256(content.encode()).hexdigest()
    size_bytes = len(content.encode())

    document_id = rag_storage.upsert_document(
        database_url, source_name, content_hash, size_bytes, user_id
    )

    # --- chunking span ---
    t0 = utcnow()
    chunks = chunk_text(content, chunk_size, overlap)
    t1 = utcnow()

    if not chunks:
        raise ValueError("Document content produced no valid chunks after processing.")

    if trace_id:
        add_span(
            database_url=database_url,
            trace_id=trace_id,
            name="ingest.chunking",
            started_at=t0,
            ended_at=t1,
            latency_ms=int((t1 - t0).total_seconds() * 1000),
            status="ok",
            metadata={"chunk_count": len(chunks), "source_name": source_name},
        )

    # --- embedding span (covers all chunks) ---
    t_embed_start = utcnow()
    for idx, chunk in enumerate(chunks):
        chunk_id = rag_storage.save_chunk(
            database_url, document_id, idx, chunk, {"source_name": source_name}
        )
        vector = await embed_provider.embed(chunk)
        rag_storage.save_embedding(database_url, chunk_id, vector)
    t_embed_end = utcnow()

    if trace_id:
        add_span(
            database_url=database_url,
            trace_id=trace_id,
            name="ingest.embedding",
            started_at=t_embed_start,
            ended_at=t_embed_end,
            latency_ms=int((t_embed_end - t_embed_start).total_seconds() * 1000),
            status="ok",
            metadata={"chunk_count": len(chunks)},
        )

    return {"document_id": document_id, "chunk_count": len(chunks)}
