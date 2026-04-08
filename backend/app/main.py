import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from psycopg import connect
from psycopg.errors import Error as PsycopgError
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.auth.router import router as auth_router
from app.auth.storage import ensure_user_tables
from app.config import settings
from app.conversations.router import router as conversations_router
from app.conversations.storage import ensure_conversation_tables
from app.logging_config import configure_logging
from app.rag.router import router as rag_router
from app.rag.storage import ensure_rag_tables
from app.tracing.storage import (
    create_trace,
    ensure_trace_tables,
    finish_trace,
    utcnow,
)

configure_logging(log_level="INFO", log_format="json")
logger = structlog.get_logger()

# ---------------------------------------------------------------------------
# Rate limiter (shared across all routers via app.state)
# ---------------------------------------------------------------------------
limiter = Limiter(key_func=get_remote_address, default_limits=["200/minute"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_user_tables(settings.database_url)
    ensure_trace_tables(settings.database_url)
    ensure_rag_tables(settings.database_url, settings.rag_embed_dim)
    ensure_conversation_tables(settings.database_url)
    yield


app = FastAPI(
    title="Multi-Agent Document Intelligence API",
    version="0.1.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics — exposes /metrics endpoint automatically
Instrumentator().instrument(app).expose(app, include_in_schema=False)


@app.middleware("http")
async def trace_middleware(request: Request, call_next):
    trace_id = str(uuid.uuid4())
    request.state.trace_id = trace_id
    started_at = utcnow()

    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        trace_id=trace_id,
        method=request.method,
        path=request.url.path,
    )

    try:
        create_trace(
            settings.database_url, trace_id, request.method, request.url.path, started_at
        )
    except Exception:
        pass  # Never fail a request because of tracing

    t0 = time.monotonic()
    response = await call_next(request)
    latency_ms = int((time.monotonic() - t0) * 1000)

    logger.info(
        "request_completed",
        status_code=response.status_code,
        latency_ms=latency_ms,
    )

    try:
        user_id: int | None = getattr(request.state, "user_id", None)
        finish_trace(
            settings.database_url, trace_id, response.status_code, utcnow(), latency_ms,
            user_id=user_id,
        )
    except Exception:
        pass

    response.headers["X-Trace-Id"] = trace_id
    return response


app.include_router(auth_router)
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

