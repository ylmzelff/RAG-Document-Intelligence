"""Extract plain-text content from uploaded files.

Supported formats: PDF (.pdf), Word (.docx), plain text (.txt), Markdown (.md).
All extractors return a clean UTF-8 string suitable for chunking and embedding.
"""

from __future__ import annotations

import io
from typing import Final

# Mapping from file extension → canonical MIME type
_EXT_TO_MIME: Final[dict[str, str]] = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset(_EXT_TO_MIME)


def mime_from_filename(filename: str) -> str:
    """Return the MIME type inferred from *filename*'s extension.

    Raises:
        ValueError: If the extension is not supported.
    """
    import os

    ext = os.path.splitext(filename)[1].lower()
    mime = _EXT_TO_MIME.get(ext)
    if mime is None:
        supported = ", ".join(sorted(_EXT_TO_MIME))
        raise ValueError(
            f"Unsupported file extension: {ext!r}. Accepted extensions: {supported}"
        )
    return mime


def extract_text(content: bytes, mime_type: str) -> str:
    """Extract plain UTF-8 text from raw *content* bytes.

    Args:
        content:   Raw file bytes (from UploadFile.read()).
        mime_type: MIME type string (use ``mime_from_filename`` if unknown).

    Returns:
        Extracted plain-text string ready for the RAG pipeline.

    Raises:
        ValueError: For unsupported types or parsing failures.
    """
    if mime_type in ("text/plain", "text/markdown"):
        return content.decode("utf-8", errors="replace")

    if mime_type == "application/pdf":
        return _extract_pdf(content)

    if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return _extract_docx(content)

    supported = ", ".join(sorted(_EXT_TO_MIME.values()))
    raise ValueError(
        f"Unsupported MIME type: {mime_type!r}. Accepted types: {supported}"
    )


def _extract_pdf(content: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("pypdf package is required for PDF ingestion.") from exc

    try:
        reader = PdfReader(io.BytesIO(content))
        pages: list[str] = []
        for page in reader.pages:
            text = page.extract_text()
            if text and text.strip():
                pages.append(text.strip())

        if not pages:
            raise ValueError(
                "PDF produced no extractable text. "
                "Scanned/image-only PDFs are not supported."
            )
        return "\n\n".join(pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"PDF parsing failed: {exc}") from exc


def _extract_docx(content: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise ValueError("python-docx package is required for DOCX ingestion.") from exc

    try:
        doc = Document(io.BytesIO(content))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        if not paragraphs:
            raise ValueError("DOCX produced no extractable text.")
        return "\n\n".join(paragraphs)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"DOCX parsing failed: {exc}") from exc
