"""Tests for the personal knowledge index store."""

from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from knowledge_qa_app.embedding_backends import (
    HashingKnowledgeEmbeddingModel,
    build_embedding_model,
)
from knowledge_qa_app.index_store import KnowledgeIndexStore
from shared.config import Settings


class TinyEmbeddingModel:
    """Deterministic test embedding backend."""

    backend_name = "hashing"
    model_name = "tiny"
    dimension = 2

    def embed(self, text: str) -> list[float]:
        if "python" in text.lower():
            return [1.0, 0.0]
        return [0.0, 1.0]

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


def _settings(tmp_path: Path) -> Settings:
    docs = tmp_path / "docs"
    docs.mkdir()
    return Settings(
        llm_api_key="test",
        knowledge_docs_dir=docs,
        knowledge_index_path=tmp_path / "index.json",
        embedding_backend="hashing",
    )


def test_index_store_builds_saves_and_searches(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    (settings.knowledge_docs_dir / "python.md").write_text(
        "Python examples belong here.", encoding="utf-8"
    )
    store = KnowledgeIndexStore(settings, embedding_model=TinyEmbeddingModel())

    snapshot = store.rebuild()
    _, results = store.search("python", top_k=1)

    assert settings.knowledge_index_path.exists()
    assert len(snapshot.documents) == 1
    assert snapshot.graph.entities
    assert snapshot.graph.relations
    assert results[0].chunk.source_id == "python.md"


def test_index_store_marks_changed_documents_stale(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    path = settings.knowledge_docs_dir / "note.txt"
    path.write_text("first", encoding="utf-8")
    store = KnowledgeIndexStore(settings, embedding_model=TinyEmbeddingModel())
    store.rebuild()

    path.write_text("second version with more text", encoding="utf-8")

    assert store.status().stale is True


def test_auto_embedding_falls_back_to_hashing_when_openai_fails() -> None:
    client = MagicMock()
    client.embeddings.create.side_effect = RuntimeError("embedding service unavailable")
    settings = Settings(llm_api_key="test", embedding_backend="auto")

    model = build_embedding_model(settings, client=client)

    assert isinstance(model, HashingKnowledgeEmbeddingModel)


def test_openai_embedding_backend_is_used_when_available() -> None:
    client = MagicMock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.2, 0.8])]
    )
    settings = Settings(llm_api_key="test", embedding_backend="auto")

    model = build_embedding_model(settings, client=client)

    assert model.backend_name == "openai"
    assert model.dimension == 2
