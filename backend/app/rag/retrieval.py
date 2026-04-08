from typing import Any

from app.config import settings
from app.providers.base import EmbeddingProvider
from app.rag import storage as rag_storage
from app.rag.reranker import rerank
from app.tracing.storage import add_span, utcnow


async def retrieve(
    *,
    database_url: str,
    question: str,
    embed_provider: EmbeddingProvider,
    trace_id: str | None,
    top_k: int,
    threshold: float,
    user_id: int,
    document_id: int | None = None,
) -> list[dict[str, Any]]:
    """Embed *question* and return the top-k most similar chunks owned by *user_id*.

    When *document_id* is provided the search is scoped to that single document.
    """
    t0 = utcnow()
    query_vector = await embed_provider.embed(question)
    results = rag_storage.search_similar(
        database_url, query_vector, top_k, threshold, user_id, document_id=document_id
    )
    t1 = utcnow()

    if trace_id:
        add_span(
            database_url=database_url,
            trace_id=trace_id,
            name="retrieval.search",
            started_at=t0,
            ended_at=t1,
            latency_ms=int((t1 - t0).total_seconds() * 1000),
            status="ok",
            metadata={"question": question, "top_k": top_k, "result_count": len(results)},
        )

    if results and settings.rag_rerank_enabled:
        t2 = utcnow()
        results = rerank(question, results, top_n=settings.rag_rerank_top_n)
        t3 = utcnow()
        if trace_id:
            add_span(
                database_url=database_url,
                trace_id=trace_id,
                name="retrieval.rerank",
                started_at=t2,
                ended_at=t3,
                latency_ms=int((t3 - t2).total_seconds() * 1000),
                status="ok",
                metadata={"top_n": settings.rag_rerank_top_n, "model": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
            )

    return results
