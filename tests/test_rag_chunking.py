"""Tests for RAG chunking."""

import pytest
from chunking import chunk_document, chunk_documents
from rag_models import SourceDocument


def test_chunk_document_uses_overlap_and_metadata() -> None:
    document = SourceDocument(
        source_id="guide.md",
        text="Alpha agents plan carefully. Beta agents retrieve facts. Gamma agents answer.",
        metadata={"kind": "note"},
    )

    chunks = chunk_document(document, chunk_size=35, overlap=10)

    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "guide.md#1"
    assert chunks[0].metadata == {"kind": "note"}
    assert chunks[1].start_char < chunks[0].end_char


def test_chunk_documents_rejects_invalid_overlap() -> None:
    document = SourceDocument(source_id="one", text="hello world")

    with pytest.raises(ValueError, match="overlap"):
        chunk_documents([document], chunk_size=10, overlap=10)
