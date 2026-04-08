"""Cross-encoder re-ranking for RAG retrieval results.

Uses ``cross-encoder/ms-marco-MiniLM-L-6-v2`` from HuggingFace to score
(question, passage) pairs and re-order retrieved chunks by relevance.

The model is loaded lazily on first use so container startup remains fast.
Model size is ~80 MB and is cached by sentence-transformers after first load.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers.cross_encoder import CrossEncoder

_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_lock = threading.Lock()
_cross_encoder: "CrossEncoder | None" = None


def _get_model() -> "CrossEncoder":
    global _cross_encoder
    if _cross_encoder is None:
        with _lock:
            if _cross_encoder is None:  # double-checked locking
                from sentence_transformers.cross_encoder import CrossEncoder
                _cross_encoder = CrossEncoder(_MODEL_NAME)
    return _cross_encoder


def rerank(question: str, chunks: list[dict], top_n: int) -> list[dict]:
    """Re-score *chunks* against *question* and return the top-n by score.

    Falls back to original order if sentence-transformers is not installed.
    """
    if not chunks:
        return chunks

    try:
        model = _get_model()
    except ImportError:
        return chunks[:top_n]

    pairs = [(question, c["chunk_text"]) for c in chunks]
    scores: list[float] = model.predict(pairs).tolist()  # type: ignore[call-overload]

    scored = sorted(
        [dict(**c, rerank_score=round(s, 6)) for c, s in zip(chunks, scores)],
        key=lambda x: x["rerank_score"],
        reverse=True,
    )
    return scored[:top_n]
