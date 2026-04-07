from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.config import settings
from app.providers.base import ProviderConfigurationError, ProviderRequestError
from app.providers.factory import get_embedding_provider, get_provider
from app.rag import ingestion, retrieval
from app.tracing.storage import add_span, utcnow

router = APIRouter(prefix="/v1", tags=["rag"])


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    source_name: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)


class IngestResponse(BaseModel):
    document_id: int
    chunk_count: int
    trace_id: str


class Citation(BaseModel):
    source_name: str
    chunk_index: int
    chunk_text: str
    similarity: float


class QARequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    debug: bool = False


class QAResponse(BaseModel):
    answer: str
    citations: list[Citation]
    trace_id: str
    retrieved_chunks: list[dict] | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a plain-text document into the vector store",
)
async def ingest_endpoint(request: Request, body: IngestRequest) -> IngestResponse:
    if len(body.content.encode()) > settings.rag_max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Content exceeds the {settings.rag_max_upload_bytes // 1024 // 1024} MB limit.",
        )

    trace_id: str | None = getattr(request.state, "trace_id", None)
    embed_provider = get_embedding_provider(settings)

    try:
        result = await ingestion.ingest_document(
            database_url=settings.database_url,
            source_name=body.source_name,
            content=body.content,
            embed_provider=embed_provider,
            trace_id=trace_id,
            chunk_size=settings.rag_chunk_size,
            overlap=settings.rag_chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )
    except ProviderConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        )
    except ProviderRequestError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )

    return IngestResponse(
        document_id=result["document_id"],
        chunk_count=result["chunk_count"],
        trace_id=trace_id or "",
    )


@router.post(
    "/qa",
    response_model=QAResponse,
    summary="Answer a question using RAG over ingested documents",
)
async def qa_endpoint(request: Request, body: QARequest) -> QAResponse:
    trace_id: str | None = getattr(request.state, "trace_id", None)
    embed_provider = get_embedding_provider(settings)
    llm_provider = get_provider(settings)

    # --- retrieve relevant chunks ---
    try:
        chunks = await retrieval.retrieve(
            database_url=settings.database_url,
            question=body.question,
            embed_provider=embed_provider,
            trace_id=trace_id,
            top_k=settings.rag_top_k,
            threshold=settings.rag_similarity_threshold,
        )
    except (ProviderConfigurationError, ProviderRequestError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )

    if not chunks:
        return QAResponse(
            answer="No relevant documents found for your question.",
            citations=[],
            trace_id=trace_id or "",
        )

    # --- build prompt ---
    context_parts = [
        f"[{i + 1}] (Source: {c['source_name']}, chunk {c['chunk_index']})\n{c['chunk_text']}"
        for i, c in enumerate(chunks)
    ]
    context = "\n\n".join(context_parts)
    prompt = (
        "You are a helpful assistant. Answer the question based only on the provided context.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {body.question}\n\n"
        "Answer concisely and cite the source numbers (e.g., [1], [2]) where relevant."
    )

    # --- generate answer ---
    t0 = utcnow()
    try:
        answer = await llm_provider.generate(prompt)
    except (ProviderConfigurationError, ProviderRequestError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    t1 = utcnow()

    if trace_id:
        add_span(
            database_url=settings.database_url,
            trace_id=trace_id,
            name="qa.generate",
            started_at=t0,
            ended_at=t1,
            latency_ms=int((t1 - t0).total_seconds() * 1000),
            status="ok",
            metadata={"model": getattr(llm_provider, "model", "unknown")},
        )

    citations = [
        Citation(
            source_name=c["source_name"],
            chunk_index=c["chunk_index"],
            chunk_text=c["chunk_text"],
            similarity=round(float(c["similarity"]), 4),
        )
        for c in chunks
    ]

    return QAResponse(
        answer=answer,
        citations=citations,
        trace_id=trace_id or "",
        retrieved_chunks=chunks if body.debug else None,
    )
