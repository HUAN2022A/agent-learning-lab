"""Data models for the local RAG module."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class SourceDocument(BaseModel):
    """Raw document accepted by the indexing pipeline."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1)
    metadata: dict[str, str] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """A searchable chunk derived from a source document."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1, max_length=180)
    source_id: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    metadata: dict[str, str] = Field(default_factory=dict)


class IndexedChunk(BaseModel):
    """A chunk stored together with its embedding vector."""

    model_config = ConfigDict(extra="forbid")

    chunk: DocumentChunk
    embedding: list[float] = Field(min_length=1)


class SearchResult(BaseModel):
    """One ranked retrieval result."""

    model_config = ConfigDict(extra="forbid")

    chunk: DocumentChunk
    score: float = Field(ge=0, le=1)


class Citation(BaseModel):
    """Citation metadata exposed in grounded answers."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    chunk_id: str
    score: float


class GroundedAnswer(BaseModel):
    """Answer text plus the citations used to produce it."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    citations: list[Citation]


class IndexSnapshot(BaseModel):
    """Serializable on-disk representation of a vector index."""

    model_config = ConfigDict(extra="forbid")

    embedding_dimension: int
    chunks: list[IndexedChunk]


def source_document_from_path(path: Path) -> SourceDocument:
    """Load one UTF-8 text file into a source document."""
    resolved = path.resolve()
    return SourceDocument(
        source_id=resolved.name,
        text=resolved.read_text(encoding="utf-8"),
        metadata={"path": str(resolved)},
    )
