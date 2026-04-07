from typing import Any

from app.providers.base import EmbeddingProvider
from app.rag import storage as rag_storage
from app.tracing.storage import add_span, utcnow


async def retrieve(
    *,
    database_url: str,
    question: str,
    embed_provider: EmbeddingProvider,
    trace_id: str | None,
    top_k: int,
    threshold: float,
) -> list[dict[str, Any]]:
    """Embed *question* and return the top-k most similar chunks from the DB.

    Each result dict contains: chunk_id, chunk_text, chunk_index, metadata,
    document_id, source_name, similarity.
    """
    t0 = utcnow()
    query_vector = await embed_provider.embed(question)
    results = rag_storage.search_similar(database_url, query_vector, top_k, threshold)
    t1 = utcnow()

    if trace_id:
        add_span(
            database_url=database_url,
            trace_id=trace_id,
            name="retrieval.search",
            started_at=t0,
            ended_at=t1,
            latency_ms=int((t1 - t0).total_seconds() * 1000),
            status =  "ok",
            metadata={"question": question, "top_k": top_k, "result_count": len(results)},
        )

    return results
