"""Tests for personal knowledge QA service."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from knowledge_qa_app.index_store import KnowledgeIndexStore
from knowledge_qa_app.qa_service import INSUFFICIENT_ANSWER, KnowledgeQAService
from shared.config import Settings
from tests.test_knowledge_index_store import TinyEmbeddingModel


def _settings(tmp_path: Path) -> Settings:
    docs = tmp_path / "docs"
    docs.mkdir()
    return Settings(
        llm_api_key="test",
        knowledge_docs_dir=docs,
        knowledge_index_path=tmp_path / "index.json",
        embedding_backend="hashing",
    )


def test_qa_service_answers_with_citations(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    (settings.knowledge_docs_dir / "python.md").write_text(
        "Python is used for readable examples.", encoding="utf-8"
    )
    store = KnowledgeIndexStore(settings, embedding_model=TinyEmbeddingModel())
    store.rebuild()
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Python is cited. [1]"))]
    )
    service = KnowledgeQAService(settings, index_store=store, client=client)

    response = service.ask("python examples", top_k=1)

    assert response.answer == "Python is cited. [1]"
    assert response.citations[0].source_id == "python.md"
    assert response.retrieved_chunks[0].chunk_id == "python.md#1"
    assert any(entity.label == "python" for entity in response.graph_entities)


def test_qa_service_refuses_when_no_retrieval_results(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = KnowledgeIndexStore(settings, embedding_model=TinyEmbeddingModel())
    service = KnowledgeQAService(settings, index_store=store, client=MagicMock())

    response = service.ask("missing", top_k=1)

    assert response.answer == INSUFFICIENT_ANSWER
    assert response.citations == []
    assert response.retrieved_chunks == []
