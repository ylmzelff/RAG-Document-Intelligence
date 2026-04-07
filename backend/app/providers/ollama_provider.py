import json
from collections.abc import AsyncIterator

import httpx

from app.providers.base import LLMProvider, ProviderRequestError


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout_seconds: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def generate(self, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload = {"model": self.model, "prompt": prompt, "stream": False}

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["response"]
        except KeyError as exc:
            raise ProviderRequestError("Ollama response format is invalid") from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"Ollama request failed: {exc}") from exc

    async def generate_stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream tokens from Ollama's /api/generate endpoint.

        Ollama streams newline-delimited JSON objects:
          {"response": "<token>", "done": false}
          ...
          {"response": "", "done": true, ...}
        """
        url = f"{self.base_url}/api/generate"
        payload = {"model": self.model, "prompt": prompt, "stream": True}

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async with client.stream("POST", url, json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        token: str = data.get("response", "")
                        if token:
                            yield token
                        if data.get("done", False):
                            break
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"Ollama streaming request failed: {exc}") from exc


class OllamaEmbeddingProvider:
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout_seconds: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def embed(self, text: str) -> list[float]:
        url = f"{self.base_url}/api/embeddings"
        payload = {"model": self.model, "prompt": text}

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["embedding"]
        except KeyError as exc:
            raise ProviderRequestError("Ollama embedding response format is invalid") from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"Ollama embedding request failed: {exc}") from exc
