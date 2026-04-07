import pytest
from unittest.mock import AsyncMock, MagicMock, patch

FAKE_VECTOR = [0.0] * 768
FAKE_CHUNKS = [
    {
        "chunk_id": 1,
        "chunk_text": "The capital of France is Paris.",
        "chunk_index": 0,
        "metadata": {},
        "document_id": 1,
        "source_name": "geography.txt",
        "similarity": 0.92,
    }
]


def _make_embed_mock():
    m = MagicMock()
    m.embed = AsyncMock(return_value=FAKE_VECTOR)
    return m


def _make_llm_mock(answer: str = "Paris is the capital of France."):
    m = MagicMock()
    m.model = "test-model"
    m.generate = AsyncMock(return_value=answer)
    return m


def test_qa_success(client):
    with (
        patch("app.rag.router.get_embedding_provider", return_value=_make_embed_mock()),
        patch("app.rag.router.get_provider", return_value=_make_llm_mock()),
        patch("app.rag.storage.search_similar", return_value=FAKE_CHUNKS),
        patch("app.rag.retrieval.add_span"),
        patch("app.rag.router.add_span"),
    ):
        response = client.post("/v1/qa", json={"question": "What is the capital of France?"})

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Paris is the capital of France."
    assert len(data["citations"]) == 1
    assert data["citations"][0]["source_name"] == "geography.txt"
    assert data["citations"][0]["chunk_index"] == 0
    assert "trace_id" in data
    assert data["retrieved_chunks"] is None   # debug=False by default


def test_qa_debug_flag_returns_chunks(client):
    with (
        patch("app.rag.router.get_embedding_provider", return_value=_make_embed_mock()),
        patch("app.rag.router.get_provider", return_value=_make_llm_mock()),
        patch("app.rag.storage.search_similar", return_value=FAKE_CHUNKS),
        patch("app.rag.retrieval.add_span"),
        patch("app.rag.router.add_span"),
    ):
        response = client.post(
            "/v1/qa", json={"question": "What is the capital of France?", "debug": True}
        )

    assert response.status_code == 200
    assert response.json()["retrieved_chunks"] is not None


def test_qa_no_documents_returns_graceful_message(client):
    with (
        patch("app.rag.router.get_embedding_provider", return_value=_make_embed_mock()),
        patch("app.rag.router.get_provider", return_value=_make_llm_mock()),
        patch("app.rag.storage.search_similar", return_value=[]),
        patch("app.rag.retrieval.add_span"),
    ):
        response = client.post("/v1/qa", json={"question": "Are there any documents?"})

    assert response.status_code == 200
    data = response.json()
    assert data["citations"] == []
    assert "No relevant documents" in data["answer"]


def test_qa_empty_question_rejected(client):
    response = client.post("/v1/qa", json={"question": ""})
    assert response.status_code == 422
