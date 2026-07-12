"""Tests for the personal knowledge QA FastAPI app."""

from pathlib import Path

from fastapi.testclient import TestClient

from knowledge_qa_app.app import create_app
from shared.config import Settings


def _settings(tmp_path: Path) -> Settings:
    docs = tmp_path / "docs"
    docs.mkdir()
    return Settings(
        knowledge_docs_dir=docs,
        knowledge_index_path=tmp_path / "index.json",
        embedding_backend="hashing",
    )


def test_home_returns_static_page(tmp_path: Path) -> None:
    client = TestClient(create_app(_settings(tmp_path)))

    response = client.get("/")

    assert response.status_code == 200
    assert "个人知识问答" in response.text


def test_health_reports_index_status(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    client = TestClient(create_app(settings))

    response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["index"]["exists"] is False


def test_index_endpoint_rebuilds_index(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    (settings.knowledge_docs_dir / "guide.md").write_text("RAG guide", encoding="utf-8")
    client = TestClient(create_app(settings))

    response = client.post("/api/index")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "indexed"
    assert payload["document_count"] == 1
    assert payload["used_backend"] == "hashing"


def test_ask_endpoint_refuses_without_documents(tmp_path: Path) -> None:
    client = TestClient(create_app(_settings(tmp_path)))

    response = client.post("/api/ask", json={"question": "What is this?", "top_k": 3})

    assert response.status_code == 200
    payload = response.json()
    assert payload["citations"] == []
    assert payload["retrieved_chunks"] == []
