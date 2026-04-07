from collections.abc import AsyncIterator
from typing import Protocol


class ProviderError(Exception):
    """Base exception type for provider failures."""


class ProviderConfigurationError(ProviderError):
    """Raised when provider settings are invalid or missing."""


class ProviderRequestError(ProviderError):
    """Raised when provider HTTP request fails."""


class LLMProvider(Protocol):
    name: str

    async def generate(self, prompt: str) -> str:
        """Generate a complete text response from a prompt."""

    def generate_stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream the response one token at a time as an async iterator."""


class EmbeddingProvider(Protocol):
    name: str

    async def embed(self, text: str) -> list[float]:
        """Produce a fixed-length embedding vector for text."""
