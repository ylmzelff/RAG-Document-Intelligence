import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from psycopg import connect
from psycopg.errors import Error as PsycopgError

from app.config import settings
from app.conversations.router import router as conversations_router
from app.conversations.storage import ensure_conversation_tables
from app.rag.router import router as rag_router
from app.rag.storage import ensure_rag_tables
from app.tracing.storage import (
    create_trace,
    ensure_trace_tables,
    finish_trace,
    utcnow,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_trace_tables(settings.database_url)
    ensure_rag_tables(settings.database_url, settings.rag_embed_dim)
    ensure_conversation_tables(settings.database_url)
    yield


app = FastAPI(
    title="Multi-Agent Document Intelligence API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def trace_middleware(request: Request, call_next):
    trace_id = str(uuid.uuid4())
    request.state.trace_id = trace_id
    started_at = utcnow()

    try:
        create_trace(
            settings.database_url, trace_id, request.method, request.url.path, started_at
        )
    except Exception:
        pass  # Never fail a request because of tracing

    t0 = time.monotonic()
    response = await call_next(request)
    latency_ms = int((time.monotonic() - t0) * 1000)

    try:
        finish_trace(
            settings.database_url, trace_id, response.status_code, utcnow(), latency_ms
        )
    except Exception:
        pass

    response.headers["X-Trace-Id"] = trace_id
    return response


app.include_router(rag_router)
app.include_router(conversations_router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/health/db")
def health_db() -> dict:
    try:
        with connect(settings.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return {"status": "ok", "database": "reachable"}
    except PsycopgError as exc:
        return {"status": "degraded", "database": "unreachable", "error": str(exc)}

