"""Configuration for Campus Policy Helpdesk."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with validation."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # LLM Configuration (optional; the app works offline without any provider)
    OPENAI_API_KEY: str | None = Field(default=None, description="OpenAI API key (sk-...)")
    OPENAI_MODEL: str = Field(default="gpt-4o-mini", description="OpenAI chat model")
    LLM_PROVIDER: str = Field(default="offline", description="openai, ollama, or offline")
    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434", description="Ollama API base URL")
    OLLAMA_MODEL: str = Field(default="llama3.1", description="Ollama model name")

    # Vector Database
    CHROMA_PERSIST_DIR: str = Field(default="./chroma_db", description="Persistent ChromaDB directory")
    EMBEDDING_MODEL: str = Field(default="hashed-tf-v1", description="Embedding strategy label")

    # Durable storage for the hosted app (optional; in-memory index if unset)
    SUPABASE_URL: str | None = Field(default=None, description="Supabase project URL")
    SUPABASE_SERVICE_KEY: str | None = Field(
        default=None, description="Supabase service-role key (server-side only)"
    )

    # Chunking (characters)
    CHUNK_SIZE: int = Field(default=800, description="Chunk size in characters")
    CHUNK_OVERLAP: int = Field(default=150, description="Chunk overlap in characters")
    TOP_K: int = Field(default=8, description="Number of chunks to retrieve")

    # Documents / uploads
    SAMPLE_DOCUMENTS_DIR: str = Field(default="./sample_documents", description="Bundled sample PDFs")
    AUTOLOAD_SAMPLES: bool = Field(default=True, description="Index bundled samples when the store is empty")
    MAX_UPLOAD_MB: int = Field(default=25, description="Maximum size per uploaded PDF")

    # Application
    HOST_PORT: str = Field(default="8000", description="Host port published by Docker Compose")
    ENVIRONMENT: str = Field(default="development", description="Development or production")
    ALLOWED_HOSTS: str = Field(
        default="",
        description=(
            "Comma-separated Host header allowlist, e.g. 'helpdesk.example.edu'. "
            "Empty disables host checking (local development)."
        ),
    )
    RATE_LIMIT_PER_MINUTE: int = Field(
        default=60,
        ge=0,
        description=(
            "Per-client request cap for query/upload endpoints each minute. "
            "0 disables the limiter."
        ),
    )

    @property
    def is_production(self) -> bool:
        """True when the app should hide developer surfaces and tighten defaults."""
        return self.ENVIRONMENT.strip().lower() == "production"

    @property
    def allowed_hosts(self) -> list[str]:
        """Parse ALLOWED_HOSTS into a list, ignoring blanks and duplicates."""
        hosts = (host.strip() for host in self.ALLOWED_HOSTS.split(","))
        return list(dict.fromkeys(host for host in hosts if host))


# Singleton instance
settings = Settings()


def is_openai_provider() -> bool:
    """Check if OpenAI is the configured provider."""
    return settings.LLM_PROVIDER == "openai"


def is_ollama_provider() -> bool:
    """Check if Ollama is the configured provider."""
    return settings.LLM_PROVIDER == "ollama"


if __name__ == "__main__":
    # Simple test when run directly
    print(f"Configuration loaded: environment={settings.ENVIRONMENT}")
    print(f"Provider: {settings.LLM_PROVIDER}")
    print(f"Chunk size: {settings.CHUNK_SIZE}, overlap: {settings.CHUNK_OVERLAP}")
    print(f"Vector store: {settings.CHROMA_PERSIST_DIR}")
