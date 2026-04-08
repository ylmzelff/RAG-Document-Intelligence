import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app
from app.auth.models import UserOut
from app.auth.dependencies import get_current_user


@pytest.fixture
def client():
    """TestClient with all external I/O (DB + tracing) patched out."""
    mock_user = UserOut(id=1, email="test@example.com", is_active=True)
    app.dependency_overrides[get_current_user] = lambda: mock_user
    with (
        patch("app.main.ensure_trace_tables"),
        patch("app.main.ensure_rag_tables"),
        patch("app.main.ensure_conversation_tables"),
        patch("app.main.ensure_user_tables"),
    ):
        with TestClient(app) as c:
            yield c
    app.dependency_overrides.pop(get_current_user, None)
