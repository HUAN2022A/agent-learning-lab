"""Environment-backed application settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration shared by all learning modules."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    structured_output_max_retries: int = Field(default=2, ge=0, le=5)
    knowledge_docs_dir: Path = Path("knowledge_docs")
    knowledge_index_path: Path = Path(".knowledge_qa/index.json")
    embedding_model: str = "text-embedding-3-small"
    embedding_backend: Literal["openai", "hashing", "auto"] = "auto"
    log_level: Literal["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"] = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process settings, loading them only once."""
    return Settings()
