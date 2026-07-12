"""Embedding backends for the personal knowledge QA app."""

from collections.abc import Iterable
from typing import Protocol, cast

from embeddings import HashingEmbeddingModel
from openai import OpenAI

from shared.config import Settings
from shared.exceptions import ConfigurationError


class EmbeddingModel(Protocol):
    """Embedding backend contract."""

    dimension: int
    backend_name: str
    model_name: str

    def embed(self, text: str) -> list[float]:
        """Embed one text."""

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        """Embed many texts."""


class HashingKnowledgeEmbeddingModel:
    """Knowledge app wrapper around the local hashing embedding model."""

    backend_name = "hashing"
    model_name = "hashing-bow"

    def __init__(self, dimension: int = 256) -> None:
        """Create a hashing embedding backend."""
        self._model = HashingEmbeddingModel(dimension=dimension)
        self.dimension = self._model.dimension

    def embed(self, text: str) -> list[float]:
        """Embed one text."""
        return self._model.embed(text)

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        """Embed many texts."""
        return self._model.embed_many(texts)


class OpenAIEmbeddingModel:
    """OpenAI-compatible embedding backend."""

    backend_name = "openai"

    def __init__(self, client: OpenAI, model_name: str) -> None:
        """Create an OpenAI-compatible embedding backend."""
        self._client = client
        self.model_name = model_name
        self.dimension = 0

    def embed(self, text: str) -> list[float]:
        """Embed one text."""
        return self.embed_many([text])[0]

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        """Embed many texts with the configured embedding model."""
        inputs = list(texts)
        if not inputs:
            return []
        response = self._client.embeddings.create(model=self.model_name, input=inputs)
        embeddings = [list(item.embedding) for item in response.data]
        if embeddings and self.dimension == 0:
            self.dimension = len(embeddings[0])
        return embeddings


def build_embedding_model(
    settings: Settings,
    *,
    client: OpenAI | None = None,
) -> EmbeddingModel:
    """Build the configured embedding backend, falling back in auto mode."""
    if settings.embedding_backend == "hashing":
        return HashingKnowledgeEmbeddingModel()

    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value().strip():
        if settings.embedding_backend == "auto":
            return HashingKnowledgeEmbeddingModel()
        raise ConfigurationError("LLM_API_KEY is required for OpenAI embeddings.")

    if client is None:
        from shared.client import build_client

        client = build_client(settings)

    model = OpenAIEmbeddingModel(client, settings.embedding_model)
    if settings.embedding_backend == "openai":
        return model

    try:
        model.embed("embedding health check")
    except Exception:
        return HashingKnowledgeEmbeddingModel()
    return cast(EmbeddingModel, model)
