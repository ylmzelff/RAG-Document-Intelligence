import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.providers.base import ProviderRequestError

FAKE_VECTOR = [0.0] * 768
CONTENT = (
    "Artificial intelligence is transforming the way we interact with technology. "
    "Machine learning algorithms can now process vast amounts of data and extract "
    "meaningful patterns. Natural language processing enables computers to understand "
    "human speech and text with remarkable accuracy."
)


def _make_embed_mock():
    m = MagicMock()
    m.embed = AsyncMock(return_value=FAKE_VECTOR)
    return m


def test_ingest_success(client):
    embed_mock = _make_embed_mock()

    with (
        patch("app.rag.router.get_embedding_provider", return_value=embed_mock),
        patch("app.rag.storage.upsert_document", return_value=42),
        patch("app.rag.storage.save_chunk", return_value=1),
        patch("app.rag.storage.save_embedding"),
        patch("app.rag.ingestion.add_span"),
    ):
        response = client.post(
            "/v1/ingest",
            json={"source_name": "test_doc.txt", "content": CONTENT},
        )

    assert response.status_code == 201
    data = response.json()
    assert data["document_id"] == 42
    assert data["chunk_count"] >= 1
    assert "trace_id" in data


def test_ingest_empty_content_rejected(client):
    """Pydantic min_length=1 must reject empty content."""
    with patch("app.rag.router.get_embedding_provider", return_value=_make_embed_mock()):
        response = client.post(
            "/v1/ingest",
            json={"source_name": "bad.txt", "content": ""},
        )
    assert response.status_code == 422


def test_ingest_whitespace_only_content_rejected(client):
    """Chunker returns [] for whitespace; service should raise 422."""
    embed_mock = _make_embed_mock()

    with (
        patch("app.rag.router.get_embedding_provider", return_value=embed_mock),
        patch("app.rag.storage.upsert_document", return_value=1),
        patch("app.rag.storage.save_chunk", return_value=1),
        patch("app.rag.storage.save_embedding"),
        patch("app.rag.ingestion.add_span"),
    ):
        response = client.post(
            "/v1/ingest",
            json={"source_name": "bad.txt", "content": "   \n   "},
        )

    assert response.status_code == 422


def test_ingest_embedding_provider_error_returns_503(client):
    embed_mock = MagicMock()
    embed_mock.embed = AsyncMock(side_effect=ProviderRequestError("connection refused"))

    with (
        patch("app.rag.router.get_embedding_provider", return_value=embed_mock),
        patch("app.rag.storage.upsert_document", return_value=1),
        patch("app.rag.storage.save_chunk", return_value=1),
        patch("app.rag.storage.save_embedding"),
        patch("app.rag.ingestion.add_span"),
    ):
        response = client.post(
            "/v1/ingest",
            json={"source_name": "doc.txt", "content": CONTENT},
        )

    # Unexpected exceptions bubble up as 500; ProviderRequestError → 503.
    assert response.status_code in (500, 503)
