"""Tests for JWT auth endpoints: register, token, me."""
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app.main import app
from app.auth.dependencies import get_current_user
from app.auth.models import UserOut
from app.auth.security import hash_password, verify_password


# ---------------------------------------------------------------------------
# Security unit tests (no I/O)
# ---------------------------------------------------------------------------

def test_hash_and_verify_roundtrip():
    hashed = hash_password("mysecretpass")
    assert verify_password("mysecretpass", hashed) is True


def test_verify_wrong_password_returns_false():
    hashed = hash_password("correctpass")
    assert verify_password("wrongpass", hashed) is False


def test_hash_password_over_72_bytes_does_not_raise():
    """bcrypt silently truncates at 72 bytes — must not raise ValueError."""
    long_pw = "a" * 100
    hashed = hash_password(long_pw)
    assert verify_password(long_pw, hashed) is True


def test_different_calls_produce_different_hashes():
    h1 = hash_password("same")
    h2 = hash_password("same")
    # bcrypt uses random salt — two hashes of the same password must differ
    assert h1 != h2


# ---------------------------------------------------------------------------
# Endpoint tests (all DB calls mocked)
# ---------------------------------------------------------------------------

_MOCK_USER_ROW = {
    "id": 1,
    "email": "user@example.com",
    "hashed_password": hash_password("Password1"),
    "is_active": True,
    "created_at": "2026-01-01T00:00:00Z",
}


@pytest.fixture
def anon_client():
    """TestClient WITHOUT get_current_user override — for auth endpoints."""
    with (
        patch("app.main.ensure_trace_tables"),
        patch("app.main.ensure_rag_tables"),
        patch("app.main.ensure_conversation_tables"),
        patch("app.main.ensure_user_tables"),
    ):
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


class TestRegister:
    def test_register_success(self, anon_client):
        with patch("app.auth.storage.create_user", return_value=_MOCK_USER_ROW):
            res = anon_client.post(
                "/v1/auth/register",
                json={"email": "user@example.com", "password": "Password1"},
            )
        assert res.status_code == 201
        body = res.json()
        assert body["email"] == "user@example.com"
        assert "hashed_password" not in body

    def test_register_duplicate_email_returns_409(self, anon_client):
        from psycopg.errors import UniqueViolation
        with patch("app.auth.storage.create_user", side_effect=UniqueViolation()):
            res = anon_client.post(
                "/v1/auth/register",
                json={"email": "user@example.com", "password": "Password1"},
            )
        assert res.status_code == 409

    def test_register_short_password_returns_422(self, anon_client):
        res = anon_client.post(
            "/v1/auth/register",
            json={"email": "user@example.com", "password": "short"},
        )
        assert res.status_code == 422

    def test_register_invalid_email_returns_422(self, anon_client):
        res = anon_client.post(
            "/v1/auth/register",
            json={"email": "not-an-email", "password": "Password1"},
        )
        assert res.status_code == 422

    def test_register_password_72_bytes_does_not_500(self, anon_client):
        with patch("app.auth.storage.create_user", return_value=_MOCK_USER_ROW):
            res = anon_client.post(
                "/v1/auth/register",
                json={"email": "user@example.com", "password": "a" * 100},
            )
        assert res.status_code == 201


class TestToken:
    def test_login_success_returns_bearer_token(self, anon_client):
        with patch("app.auth.storage.get_user_by_email", return_value=_MOCK_USER_ROW):
            res = anon_client.post(
                "/v1/auth/token",
                data={"username": "user@example.com", "password": "Password1"},
            )
        assert res.status_code == 200
        body = res.json()
        assert body["token_type"] == "bearer"
        assert len(body["access_token"]) > 20

    def test_login_wrong_password_returns_401(self, anon_client):
        with patch("app.auth.storage.get_user_by_email", return_value=_MOCK_USER_ROW):
            res = anon_client.post(
                "/v1/auth/token",
                data={"username": "user@example.com", "password": "WrongPass1"},
            )
        assert res.status_code == 401

    def test_login_unknown_user_returns_401(self, anon_client):
        with patch("app.auth.storage.get_user_by_email", return_value=None):
            res = anon_client.post(
                "/v1/auth/token",
                data={"username": "nobody@example.com", "password": "Password1"},
            )
        assert res.status_code == 401

    def test_login_inactive_user_returns_403(self, anon_client):
        inactive = {**_MOCK_USER_ROW, "is_active": False}
        with patch("app.auth.storage.get_user_by_email", return_value=inactive):
            res = anon_client.post(
                "/v1/auth/token",
                data={"username": "user@example.com", "password": "Password1"},
            )
        assert res.status_code == 403


class TestMe:
    def _authed_client(self):
        """Return a TestClient with get_current_user overridden."""
        mock_user = UserOut(id=1, email="user@example.com", is_active=True)
        app.dependency_overrides[get_current_user] = lambda: mock_user
        return mock_user

    def test_me_returns_current_user(self, anon_client):
        mock_user = UserOut(id=1, email="user@example.com", is_active=True)
        app.dependency_overrides[get_current_user] = lambda: mock_user
        try:
            res = anon_client.get("/v1/auth/me")
            assert res.status_code == 200
            assert res.json()["email"] == "user@example.com"
        finally:
            app.dependency_overrides.pop(get_current_user, None)

    def test_me_without_token_returns_401(self, anon_client):
        app.dependency_overrides.pop(get_current_user, None)
        res = anon_client.get("/v1/auth/me")
        assert res.status_code == 401
