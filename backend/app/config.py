from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql://docintel:docintel@db:5432/docintel"

    # LLM provider selection
    llm_provider: str = "ollama"
    llm_timeout_seconds: float = 60.0

    # Ollama settings
    ollama_base_url: str = "http://host.docker.internal:11434"
    ollama_model: str = "llama3.2:1b"
    ollama_embed_model: str = "nomic-embed-text"

    # OpenAI settings
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    # Auth / JWT settings
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # RAG settings
    rag_chunk_size: int = 600
    rag_chunk_overlap: int = 100
    rag_top_k: int = 5
    rag_similarity_threshold: float = 0.3
    rag_embed_dim: int = 768          # nomic-embed-text output dimension
    rag_max_upload_bytes: int = 5 * 1024 * 1024   # 5 MB
    rag_rerank_enabled: bool = True
    rag_rerank_top_n: int = 3

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
