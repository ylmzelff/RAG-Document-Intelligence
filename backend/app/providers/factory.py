from app.config import Settings
from app.providers.base import ProviderConfigurationError
from app.providers.ollama_provider import OllamaEmbeddingProvider, OllamaProvider
from app.providers.openai_provider import OpenAIEmbeddingProvider, OpenAIProvider


def get_provider(settings: Settings):
    provider_name = settings.llm_provider.strip().lower()

    if provider_name == "openai":
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    if provider_name == "ollama":
        return OllamaProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    raise ProviderConfigurationError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Use 'openai' or 'ollama'."
    )


def get_embedding_provider(settings: Settings):
    provider_name = settings.llm_provider.strip().lower()

    if provider_name == "openai":
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key,
            model="text-embedding-3-small",
            base_url=settings.openai_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    if provider_name == "ollama":
        return OllamaEmbeddingProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embed_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    raise ProviderConfigurationError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Use 'openai' or 'ollama'."
    )
