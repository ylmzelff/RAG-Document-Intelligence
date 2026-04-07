"""Conversation and message persistence.

Tables
------
conversations : one row per chat session (id, title, timestamps)
messages      : ordered messages within a conversation (role: user | assistant)

Chunks and embeddings cascade-delete when a document is removed, so we don't
need to touch RAG tables from here.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from psycopg import connect
from app.tracing.storage import utcnow


# ---------------------------------------------------------------------------
# Schema bootstrap
# ---------------------------------------------------------------------------

def ensure_conversation_tables(database_url: str) -> None:
    """Create conversations and messages tables if they do not yet exist."""
    sql = """
    CREATE TABLE IF NOT EXISTS conversations (
        id         BIGSERIAL PRIMARY KEY,
        title      TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS messages (
        id              BIGSERIAL PRIMARY KEY,
        conversation_id BIGINT  NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role            TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
        content         TEXT    NOT NULL,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE INDEX IF NOT EXISTS messages_conv_idx
        ON messages (conversation_id, created_at ASC);
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()


# ---------------------------------------------------------------------------
# Conversation CRUD
# ---------------------------------------------------------------------------

def create_conversation(database_url: str, title: str | None = None) -> dict[str, Any]:
    """Insert a new conversation row and return its record."""
    sql = """
    INSERT INTO conversations (title)
    VALUES (%s)
    RETURNING id, title, created_at, updated_at;
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (title,))
            row = cur.fetchone()
        conn.commit()
    return {
        "id": row[0],
        "title": row[1],
        "created_at": row[2],
        "updated_at": row[3],
        "message_count": 0,
    }


def list_conversations(database_url: str) -> list[dict[str, Any]]:
    """Return all conversations ordered by most recently updated, with message counts."""
    sql = """
    SELECT
        c.id,
        c.title,
        c.created_at,
        c.updated_at,
        COUNT(m.id)::int AS message_count
    FROM conversations c
    LEFT JOIN messages m ON m.conversation_id = c.id
    GROUP BY c.id
    ORDER BY c.updated_at DESC;
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            cols = [desc.name for desc in cur.description]
            rows = cur.fetchall()
    return [dict(zip(cols, row)) for row in rows]


def get_messages(database_url: str, conversation_id: int) -> list[dict[str, Any]]:
    """Return all messages in a conversation in chronological order."""
    sql = """
    SELECT id, role, content, created_at
    FROM messages
    WHERE conversation_id = %s
    ORDER BY created_at ASC;
    """
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (conversation_id,))
            cols = [desc.name for desc in cur.description]
            rows = cur.fetchall()
    return [dict(zip(cols, row)) for row in rows]


def append_messages(
    database_url: str,
    conversation_id: int,
    user_content: str,
    assistant_content: str,
) -> None:
    """Append a user/assistant message pair and bump conversation.updated_at."""
    insert_sql = """
    INSERT INTO messages (conversation_id, role, content)
    VALUES (%s, %s, %s);
    """
    bump_sql = "UPDATE conversations SET updated_at = NOW() WHERE id = %s;"
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(insert_sql, (conversation_id, "user", user_content))
            cur.execute(insert_sql, (conversation_id, "assistant", assistant_content))
            cur.execute(bump_sql, (conversation_id,))
        conn.commit()


def conversation_exists(database_url: str, conversation_id: int) -> bool:
    """Return True if the conversation row exists."""
    sql = "SELECT 1 FROM conversations WHERE id = %s;"
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (conversation_id,))
            return cur.fetchone() is not None


def delete_conversation(database_url: str, conversation_id: int) -> bool:
    """Delete a conversation and all its messages (CASCADE).

    Returns True if deleted, False if not found.
    """
    sql = "DELETE FROM conversations WHERE id = %s RETURNING id;"
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (conversation_id,))
            row = cur.fetchone()
        conn.commit()
    return row is not None
