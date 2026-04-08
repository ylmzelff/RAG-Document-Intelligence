"""RAG HTTP endpoints.

Endpoints
---------
POST  /v1/ingest            — Ingest plain text
POST  /v1/ingest/file       — Ingest PDF / DOCX / TXT / MD file upload
GET   /v1/documents         — List all ingested documents
GET   /v1/documents/{id}    — Get single document with stats
DELETE /v1/documents/{id}   — Delete document + all its chunks/embeddings

POST  /v1/qa                — Answer a question (non-streaming)
POST  /v1/qa/stream         — Answer a question via SSE token stream

Streaming protocol (/v1/qa/stream)
------------------------------------
Each SSE frame is a JSON object on a ``data: ...`` line.

  data: {"type":"meta","citations":[...],"trace_id":"...","conversation_id":null}
  data: {"type":"token","content":"Hello"}
  data: {"type":"token","content":" world"}
  data: [DONE]

On mid-stream error:
  data: {"type":"error","detail":"..."}
  data: [DONE]
"""

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.auth.dependencies import get_current_user
from app.auth.models import UserOut
from app.config import settings
from app.conversations import storage as conv_storage
from app.providers.base import ProviderConfigurationError, ProviderRequestError
from app.providers.factory import get_embedding_provider, get_provider
from app.rag import ingestion, retrieval
from app.rag import storage as rag_storage
from app.rag.file_parser import extract_text, mime_from_filename
from app.tracing.storage import add_span, utcnow

router = APIRouter(prefix="/v1", tags=["rag"])
_limiter = Limiter(key_func=get_remote_address)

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


class DocumentOut(BaseModel):
    id: int
    source_name: str
    size_bytes: int
    created_at: str
    chunk_count: int


class DocumentDetail(DocumentOut):
    content_hash: str


class Citation(BaseModel):
    source_name: str
    chunk_index: int
    chunk_text: str
    similarity: float


class QARequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: int | None = None
    document_id: int | None = None
    debug: bool = False


class QAResponse(BaseModel):
    answer: str
    citations: list[Citation]
    trace_id: str
    conversation_id: int | None = None
    retrieved_chunks: list[dict] | None = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_prompt(
    question: str,
    context: str,
    history: list[dict] | None = None,
) -> str:
    history_section = ""
    if history:
        turns = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in history
        )
        history_section = f"\nConversation history:\n{turns}\n"

    return (
        "You are a helpful assistant. Answer the question based ONLY on the "
        "provided context. If the context does not contain enough information, "
        "say so.\n\n"
        f"Context:\n{context}\n"
        f"{history_section}\n"
        f"Question: {question}\n\n"
        "Answer concisely and cite source numbers (e.g. [1], [2]) where relevant."
    )


def _build_context(chunks: list[dict]) -> str:
    parts = [
        f"[{i + 1}] (Source: {c['source_name']}, chunk {c['chunk_index']})\n{c['chunk_text']}"
        for i, c in enumerate(chunks)
    ]
    return "\n\n".join(parts)


async def _run_ingestion(
    database_url: str,
    source_name: str,
    content: str,
    trace_id: str | None,
    user_id: int,
) -> dict:
    """Shared ingestion logic for text and file endpoints."""
    if len(content.encode()) > settings.rag_max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Content exceeds the {settings.rag_max_upload_bytes // 1024 // 1024} MB limit.",
        )

    embed_provider = get_embedding_provider(settings)

    try:
        return await ingestion.ingest_document(
            database_url=database_url,
            source_name=source_name,
            content=content,
            embed_provider=embed_provider,
            trace_id=trace_id,
            chunk_size=settings.rag_chunk_size,
            overlap=settings.rag_chunk_overlap,
            user_id=user_id,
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


# ---------------------------------------------------------------------------
# Ingestion endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a plain-text document into the vector store",
)
@_limiter.limit("5/minute")
async def ingest_endpoint(
    request: Request,
    body: IngestRequest,
    current_user: UserOut = Depends(get_current_user),
) -> IngestResponse:
    trace_id: str | None = getattr(request.state, "trace_id", None)
    result = await _run_ingestion(
        settings.database_url, body.source_name, body.content, trace_id, current_user.id
    )
    return IngestResponse(
        document_id=result["document_id"],
        chunk_count=result["chunk_count"],
        trace_id=trace_id or "",
    )


@router.post(
    "/ingest/file",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a PDF, DOCX, or plain-text file",
)
@_limiter.limit("5/minute")
async def ingest_file_endpoint(
    request: Request,
    file: UploadFile = File(..., description="PDF, DOCX, TXT, or Markdown file"),
    source_name: str = Form(
        None,
        min_length=1,
        max_length=255,
        description="Display name; defaults to the original filename",
    ),
    current_user: UserOut = Depends(get_current_user),
) -> IngestResponse:
    filename = file.filename or "upload"
    display_name = source_name or filename
    trace_id: str | None = getattr(request.state, "trace_id", None)

    try:
        mime_type = mime_from_filename(filename)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
        )

    raw_bytes = await file.read()

    try:
        content = extract_text(raw_bytes, mime_type)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        )

    result = await _run_ingestion(settings.database_url, display_name, content, trace_id, current_user.id)
    return IngestResponse(
        document_id=result["document_id"],
        chunk_count=result["chunk_count"],
        trace_id=trace_id or "",
    )


# ---------------------------------------------------------------------------
# Document management endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/documents",
    response_model=list[DocumentOut],
    summary="List all ingested documents",
)
def list_documents(current_user: UserOut = Depends(get_current_user)) -> list[DocumentOut]:
    rows = rag_storage.list_documents(settings.database_url, current_user.id)
    return [
        DocumentOut(
            id=r["id"],
            source_name=r["source_name"],
            size_bytes=r["size_bytes"],
            created_at=r["created_at"].isoformat(),
            chunk_count=r["chunk_count"],
        )
        for r in rows
    ]


@router.get(
    "/documents/{document_id}",
    response_model=DocumentDetail,
    summary="Get a single document with stats",
)
def get_document(document_id: int, current_user: UserOut = Depends(get_current_user)) -> DocumentDetail:
    row = rag_storage.get_document_with_stats(settings.database_url, document_id, current_user.id)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found.",
        )
    return DocumentDetail(
        id=row["id"],
        source_name=row["source_name"],
        content_hash=row["content_hash"],
        size_bytes=row["size_bytes"],
        created_at=row["created_at"].isoformat(),
        chunk_count=row["chunk_count"],
    )


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Delete a document and all its chunks/embeddings",
)
def delete_document(document_id: int, current_user: UserOut = Depends(get_current_user)) -> Response:
    deleted = rag_storage.delete_document(settings.database_url, document_id, current_user.id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found.",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# QA endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/qa",
    response_model=QAResponse,
    summary="Answer a question using RAG (non-streaming)",
)
@_limiter.limit("10/minute")
async def qa_endpoint(
    request: Request,
    body: QARequest,
    current_user: UserOut = Depends(get_current_user),
) -> QAResponse:
    trace_id: str | None = getattr(request.state, "trace_id", None)
    db = settings.database_url

    if body.conversation_id is not None:
        if not conv_storage.conversation_exists(db, body.conversation_id, current_user.id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation {body.conversation_id} not found.",
            )

    embed_provider = get_embedding_provider(settings)
    llm_provider = get_provider(settings)

    try:
        chunks = await retrieval.retrieve(
            database_url=db,
            question=body.question,
            embed_provider=embed_provider,
            trace_id=trace_id,
            top_k=settings.rag_top_k,
            threshold=settings.rag_similarity_threshold,
            user_id=current_user.id,
            document_id=body.document_id,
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
            conversation_id=body.conversation_id,
        )

    history: list[dict] | None = None
    if body.conversation_id is not None:
        history = conv_storage.get_messages(db, body.conversation_id)

    context = _build_context(chunks)
    prompt = _build_prompt(body.question, context, history)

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
            database_url=db,
            trace_id=trace_id,
            name="qa.generate",
            started_at=t0,
            ended_at=t1,
            latency_ms=int((t1 - t0).total_seconds() * 1000),
            status="ok",
            metadata={"model": getattr(llm_provider, "model", "unknown")},
        )

    if body.conversation_id is not None:
        conv_storage.append_messages(
            db, body.conversation_id, body.question, answer, user_id=current_user.id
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
        conversation_id=body.conversation_id,
        retrieved_chunks=chunks if body.debug else None,
    )


@router.post(
    "/qa/stream",
    summary="Answer a question using RAG with SSE token streaming",
    response_class=StreamingResponse,
)
@_limiter.limit("10/minute")
async def qa_stream_endpoint(
    request: Request,
    body: QARequest,
    current_user: UserOut = Depends(get_current_user),
) -> StreamingResponse:
    """Stream the LLM answer token-by-token via Server-Sent Events."""
    trace_id: str | None = getattr(request.state, "trace_id", None)
    db = settings.database_url

    if body.conversation_id is not None:
        if not conv_storage.conversation_exists(db, body.conversation_id, current_user.id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation {body.conversation_id} not found.",
            )

    embed_provider = get_embedding_provider(settings)
    llm_provider = get_provider(settings)

    try:
        chunks = await retrieval.retrieve(
            database_url=db,
            question=body.question,
            embed_provider=embed_provider,
            trace_id=trace_id,
            top_k=settings.rag_top_k,
            threshold=settings.rag_similarity_threshold,
            user_id=current_user.id,
            document_id=body.document_id,
        )
    except (ProviderConfigurationError, ProviderRequestError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )

    citations = [
        {
            "source_name": c["source_name"],
            "chunk_index": c["chunk_index"],
            "chunk_text": c["chunk_text"],
            "similarity": round(float(c["similarity"]), 4),
        }
        for c in chunks
    ]

    history: list[dict] | None = None
    if body.conversation_id is not None:
        history = conv_storage.get_messages(db, body.conversation_id)

    context = _build_context(chunks) if chunks else ""
    no_docs = not chunks

    async def event_stream():
        # 1. Send metadata first (citations available immediately)
        meta = json.dumps({
            "type": "meta",
            "citations": citations,
            "trace_id": trace_id or "",
            "conversation_id": body.conversation_id,
            "no_docs": no_docs,
        })
        yield f"data: {meta}\n\n"

        if no_docs:
            token_ev = json.dumps({"type": "token", "content": "No relevant documents found for your question."})
            yield f"data: {token_ev}\n\n"
            yield "data: [DONE]\n\n"
            return

        prompt = _build_prompt(body.question, context, history)
        accumulated: list[str] = []
        t0 = utcnow()

        try:
            async for token in llm_provider.generate_stream(prompt):
                accumulated.append(token)
                token_ev = json.dumps({"type": "token", "content": token})
                yield f"data: {token_ev}\n\n"
        except (ProviderConfigurationError, ProviderRequestError) as exc:
            error_ev = json.dumps({"type": "error", "detail": str(exc)})
            yield f"data: {error_ev}\n\n"
            yield "data: [DONE]\n\n"
            return

        t1 = utcnow()
        full_answer = "".join(accumulated)

        # Record tracing span after stream completes
        if trace_id:
            try:
                add_span(
                    database_url=db,
                    trace_id=trace_id,
                    name="qa.generate_stream",
                    started_at=t0,
                    ended_at=t1,
                    latency_ms=int((t1 - t0).total_seconds() * 1000),
                    status="ok",
                    metadata={
                        "model": getattr(llm_provider, "model", "unknown"),
                        "token_count": len(accumulated),
                    },
                )
            except Exception:
                pass

        # Persist to conversation history
        if body.conversation_id is not None and full_answer:
            try:
                conv_storage.append_messages(
                    db, body.conversation_id, body.question, full_answer,
                    user_id=current_user.id,
                )
            except Exception:
                pass

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

