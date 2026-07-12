"""Tests for the local RAG vector index."""

from pathlib import Path

import pytest
from rag_models import SourceDocument
from vector_index import LocalVectorIndex


def test_vector_index_retrieves_relevant_chunk() -> None:
    index = LocalVectorIndex()
    index.add_documents(
        [
            SourceDocument(
                source_id="rag.md",
                text="RAG retrieves document chunks before generating an answer.",
            ),
            SourceDocument(
                source_id="memory.md",
                text="Long term memory stores durable user preferences.",
            ),
        ],
        chunk_size=120,
        overlap=0,
    )

    results = index.search("How does retrieval augmented generation find chunks?", top_k=1)

    assert len(results) == 1
    assert results[0].chunk.source_id == "rag.md"
    assert results[0].score > 0


def test_vector_index_persists_to_json(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    index = LocalVectorIndex()
    index.add_documents(
        [SourceDocument(source_id="agent.txt", text="Agents use tools and traces.")],
        overlap=0,
    )

    index.save(path)
    loaded = LocalVectorIndex.load(path)

    assert loaded.size == 1
    assert loaded.embedding_dimension == index.embedding_dimension
    assert loaded.search("tools", top_k=1)[0].chunk.source_id == "agent.txt"


def test_vector_index_rejects_empty_query() -> None:
    index = LocalVectorIndex()

    with pytest.raises(ValueError, match="query"):
        index.search(" ")
