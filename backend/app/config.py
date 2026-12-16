"""Settings, read once from environment variables (see .env.example)."""
import os
from dataclasses import dataclass, field


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # "local" = Ollama + Qdrant (on-prem), "azure" = Azure OpenAI + Azure AI Search
    backend: str = field(default_factory=lambda: os.getenv("RAG_BACKEND", "local").lower())
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", ""))
    knowledge_dir: str = field(default_factory=lambda: os.getenv("KNOWLEDGE_DIR", "/app/knowledge_sources"))

    top_k: int = field(default_factory=lambda: _int("TOP_K", 6))
    chunk_size: int = field(default_factory=lambda: _int("CHUNK_SIZE", 900))
    chunk_overlap: int = field(default_factory=lambda: _int("CHUNK_OVERLAP", 120))
    embed_batch_size: int = field(default_factory=lambda: _int("EMBED_BATCH_SIZE", 64))

    # local backend
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gemma3:1b"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "nomic-embed-text"))
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "http://qdrant:6333"))
    qdrant_collection: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "company_kb"))

    # azure backend
    azure_openai_endpoint: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", ""))
    azure_openai_api_key: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", ""))
    azure_chat_deployment: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1-mini"))
    azure_embed_deployment: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-small"))
    azure_embed_dimensions: int = field(default_factory=lambda: _int("AZURE_OPENAI_EMBED_DIMENSIONS", 1536))
    azure_search_endpoint: str = field(default_factory=lambda: os.getenv("AZURE_SEARCH_ENDPOINT", ""))
    azure_search_api_key: str = field(default_factory=lambda: os.getenv("AZURE_SEARCH_API_KEY", ""))
    azure_search_index: str = field(default_factory=lambda: os.getenv("AZURE_SEARCH_INDEX", "company-kb"))

    def validate(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be > 0")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        if self.backend not in ("local", "azure"):
            raise ValueError("RAG_BACKEND must be 'local' or 'azure'")
