"""Lightweight RAG evaluation metrics (no external API required).

Two metrics computed with sentence-transformers (same model already pulled
for re-ranking, so no extra download):

faithfulness_score(answer, context)
    Measures whether the answer is semantically supported by the context.
    Cosine similarity between the answer embedding and the concatenated context
    embedding. Range: [0, 1].  Higher = more faithful.

relevancy_score(question, answer)
    Measures whether the answer is on-topic for the question.
    Cosine similarity between question and answer embeddings.
    Range: [0, 1].  Higher = more relevant.

These metrics are fast proxy approximations.  For a full RAGAS evaluation
(faithfulness via NLI / LLM judge) see notebooks/rag_eval.ipynb.
"""

from __future__ import annotations

import threading

import numpy as np

_EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_lock = threading.Lock()
_embed_model = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        with _lock:
            if _embed_model is None:
                from sentence_transformers import SentenceTransformer
                _embed_model = SentenceTransformer(_EMBED_MODEL_NAME)
    return _embed_model


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def faithfulness_score(answer: str, context: str) -> float:
    """Return cosine similarity between the answer and context embeddings."""
    model = _get_embed_model()
    vecs = model.encode([answer, context], normalize_embeddings=True)
    return round(_cosine(vecs[0], vecs[1]), 4)


def relevancy_score(question: str, answer: str) -> float:
    """Return cosine similarity between the question and answer embeddings."""
    model = _get_embed_model()
    vecs = model.encode([question, answer], normalize_embeddings=True)
    return round(_cosine(vecs[0], vecs[1]), 4)


def evaluate(question: str, context: str, answer: str) -> dict:
    """Run both metrics and return a combined result dict."""
    return {
        "faithfulness": faithfulness_score(answer, context),
        "relevancy": relevancy_score(question, answer),
    }
