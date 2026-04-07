import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    """TestClient with all external I/O (DB + tracing) patched out."""
    with (
        patch("app.main.ensure_trace_tables"),
        patch("app.main.ensure_rag_tables"),
        patch("app.main.ensure_conversation_tables"),
        patch("app.main.create_trace"),
        patch("app.main.finish_trace"),
    ):
        with TestClient(app) as c:
            yield c
