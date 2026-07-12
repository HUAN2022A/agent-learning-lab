"""Document chunking utilities for local RAG."""

from collections.abc import Iterable

from rag_models import DocumentChunk, SourceDocument


def chunk_document(
    document: SourceDocument,
    *,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """Split a document into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = document.text.strip()
    chunks: list[DocumentChunk] = []
    start = 0
    chunk_number = 1
    while start < len(text):
        hard_end = min(start + chunk_size, len(text))
        end = _prefer_boundary(text, start, hard_end)
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document.source_id}#{chunk_number}",
                    source_id=document.source_id,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                    metadata=document.metadata.copy(),
                )
            )
            chunk_number += 1
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def chunk_documents(
    documents: Iterable[SourceDocument],
    *,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """Split many documents into chunks."""
    chunks: list[DocumentChunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size=chunk_size, overlap=overlap))
    return chunks


def _prefer_boundary(text: str, start: int, hard_end: int) -> int:
    if hard_end >= len(text):
        return len(text)
    window = text[start:hard_end]
    for marker in ("\n\n", "\n", ". ", "。", "? ", "! "):
        boundary = window.rfind(marker)
        if boundary >= max(1, len(window) // 2):
            return start + boundary + len(marker)
    return hard_end
