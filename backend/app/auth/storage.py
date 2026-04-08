"""User persistence layer.

Tables
------
users(id BIGSERIAL PK, email TEXT UNIQUE NOT NULL, hashed_password TEXT NOT NULL,
      is_active BOOL DEFAULT true, created_at TIMESTAMPTZ DEFAULT now())
"""

from __future__ import annotations

from psycopg import connect
from psycopg.rows import dict_row

from app.auth.security import hash_password


# ---------------------------------------------------------------------------
# Schema management
# ---------------------------------------------------------------------------

def ensure_user_tables(database_url: str) -> None:
    with connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id              BIGSERIAL PRIMARY KEY,
                    email           TEXT UNIQUE NOT NULL,
                    hashed_password TEXT NOT NULL,
                    is_active       BOOL NOT NULL DEFAULT true,
                    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
        conn.commit()


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------

def create_user(database_url: str, email: str, password: str) -> dict:
    """Hash the password and insert a new user row. Returns the created user."""
    hashed = hash_password(password)
    with connect(database_url, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO users (email, hashed_password)
                VALUES (%s, %s)
                RETURNING id, email, is_active, created_at
                """,
                (email, hashed),
            )
            row = cur.fetchone()
        conn.commit()
    return row  # type: ignore[return-value]


def get_user_by_email(database_url: str, email: str) -> dict | None:
    """Return a user dict (including hashed_password) or None."""
    with connect(database_url, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, email, hashed_password, is_active FROM users WHERE email = %s",
                (email,),
            )
            return cur.fetchone()  # type: ignore[return-value]
