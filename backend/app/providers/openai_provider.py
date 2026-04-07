import json
from collections.abc import AsyncIterator

import httpx

from app.providers.base import (
    LLMProvider,
    ProviderConfigurationError,
    ProviderRequestError,
)


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        timeout_seconds: float,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def generate(self, prompt: str) -> str:
        if not self.api_key:
            raise ProviderConfigurationError("OPENAI_API_KEY is not configured")

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload, headers=self._auth_headers())
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except KeyError as exc:
            raise ProviderRequestError("OpenAI response format is invalid") from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"OpenAI request failed: {exc}") from exc

    async def generate_stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream tokens from OpenAI's /chat/completions endpoint.

        OpenAI streams Server-Sent Events:
          data: {"choices":[{"delta":{"content":"<token>"},"finish_reason":null}]}
          ...
          data: [DONE]
        """
        if not self.api_key:
            raise ProviderConfigurationError("OPENAI_API_KEY is not configured")

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "stream": True,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async with client.stream(
                    "POST", url, json=payload, headers=self._auth_headers()
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        payload_str = line[6:]  # strip "data: " prefix
                        if payload_str == "[DONE]":
                            break
                        try:
                            data = json.loads(payload_str)
                            token = data["choices"][0]["delta"].get("content", "")
                            if token:
                                yield token
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"OpenAI streaming request failed: {exc}") from exc


class OpenAIEmbeddingProvider:
    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        timeout_seconds: float,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def embed(self, text: str) -> list[float]:
        if not self.api_key:
            raise ProviderConfigurationError("OPENAI_API_KEY is not configured")

        url = f"{self.base_url}/embeddings"
        payload = {"model": self.model, "input": text}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            return data["data"][0]["embedding"]
        except KeyError as exc:
            raise ProviderRequestError("OpenAI embedding response format is invalid") from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"OpenAI embedding request failed: {exc}") from exc
