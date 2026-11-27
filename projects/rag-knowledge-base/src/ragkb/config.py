from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAGKB_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    # Embeddings. "hashing" is deterministic and offline (tests, CI, keyless demo);
    # "ollama" calls a local Ollama server for real semantic embeddings.
    embedder: Literal["hashing", "ollama"] = "hashing"
    embedding_dim: int = 384
    ollama_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"

    # Generation. "claude" needs Anthropic credentials; "extractive" returns the best
    # passages verbatim so the whole pipeline can be exercised without an API key.
    generator: Literal["claude", "extractive"] = "claude"
    claude_model: str = "claude-opus-5-5"
    claude_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_answer_tokens: int = 16000

    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 6
    candidates: int = 24
    fts_config: str = "english"

    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
