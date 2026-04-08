import json
from datetime import datetime, timezone
from typing import Any

from psycopg import connect


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ensure_trace_tables(database_url: str) -> None:
    migration_sql = """
    ALTER TABLE traces ADD COLUMN IF NOT EXISTS
        user_id BIGINT REFERENCES users(id) ON DELETE SET NULL;
    """
    query = """
    CREATE TABLE IF NOT EXISTS traces (
        id BIGSERIAL PRIMARY KEY,
        trace_id UUID UNIQUE NOT NULL,
        user_id  BIGINT REFERENCES users(id) ON DELETE SET NULL,
        method TEXT NOT NULL,
        path TEXT NOT NULL,
        status_code INTEGER,
        started_at TIMESTAMPTZ NOT NULL,
        ended_at TIMESTAMPTZ,
        latency_ms INTEGER,
        error TEXT
    );

    CREATE TABLE IF NOT EXISTS spans (
        id BIGSERIAL PRIMARY KEY,
        trace_id UUID NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
        name TEXT NOT NULL,
        started_at TIMESTAMPTZ NOT NULL,
        ended_at TIMESTAMPTZ,
        latency_ms INTEGER,
        status TEXT,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb
    );
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(migration_sql)
            cur.execute(query)
        conn.commit()


def create_trace(
    database_url: str,
    trace_id: str,
    method: str,
    path: str,
    started_at: datetime,
) -> None:
    query = """
    INSERT INTO traces (trace_id, method, path, started_at)
    VALUES (%s, %s, %s, %s)
    ON CONFLICT (trace_id) DO NOTHING;
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (trace_id, method, path, started_at))
        conn.commit()


def finish_trace(
    database_url: str,
    trace_id: str,
    status_code: int,
    ended_at: datetime,
    latency_ms: int,
    error: str | None = None,
    user_id: int | None = None,
) -> None:
    query = """
    UPDATE traces
    SET status_code = %s,
        ended_at = %s,
        latency_ms = %s,
        error = %s,
        user_id = COALESCE(%s, user_id)
    WHERE trace_id = %s;
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (status_code, ended_at, latency_ms, error, user_id, trace_id))
        conn.commit()


def add_span(
    database_url: str,
    trace_id: str,
    name: str,
    started_at: datetime,
    ended_at: datetime,
    latency_ms: int,
    status: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    query = """
    INSERT INTO spans (trace_id, name, started_at, ended_at, latency_ms, status, metadata)
    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb);
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                query,
                (
                    trace_id,
                    name,
                    started_at,
                    ended_at,
                    latency_ms,
                    status,
                    json.dumps(metadata or {}),
                ),
            )
        conn.commit()