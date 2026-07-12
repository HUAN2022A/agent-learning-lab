"""Models for the personal knowledge QA app."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from rag_models import Citation, DocumentChunk, IndexedChunk, SearchResult

EmbeddingBackend = Literal["openai", "hashing", "auto"]
ResolvedEmbeddingBackend = Literal["openai", "hashing"]


class DocumentFingerprint(BaseModel):
    """Stable document metadata used to decide whether an index is stale."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    path: str
    suffix: str
    size_bytes: int = Field(ge=0)
    mtime_ns: int = Field(ge=0)


class LoadedDocument(BaseModel):
    """Loaded source document plus its fingerprint."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    text: str = Field(min_length=1)
    fingerprint: DocumentFingerprint


class KnowledgeIndexSnapshot(BaseModel):
    """Persisted knowledge index snapshot."""

    model_config = ConfigDict(extra="forbid")

    embedding_backend: ResolvedEmbeddingBackend
    embedding_model: str
    embedding_dimension: int
    documents: list[DocumentFingerprint]
    chunks: list[IndexedChunk]
    graph: "KnowledgeGraph" = Field(default_factory=lambda: KnowledgeGraph())


class GraphEntity(BaseModel):
    """Entity node extracted from document chunks."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    label: str
    mentions: int = Field(ge=1)
    chunk_ids: list[str]
    source_ids: list[str]


class GraphRelation(BaseModel):
    """Weighted co-occurrence relation between two entities."""

    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    weight: int = Field(ge=1)
    chunk_ids: list[str]


class KnowledgeGraph(BaseModel):
    """Local knowledge graph extracted from indexed chunks."""

    model_config = ConfigDict(extra="forbid")

    entities: list[GraphEntity] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)


class GraphContext(BaseModel):
    """GraphRAG expansion context for a question."""

    model_config = ConfigDict(extra="forbid")

    entities: list[GraphEntity] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)


class IndexStatus(BaseModel):
    """Index status exposed by the app."""

    model_config = ConfigDict(extra="forbid")

    exists: bool
    stale: bool
    document_count: int
    chunk_count: int
    entity_count: int
    relation_count: int
    used_backend: str | None
    docs_dir: Path
    index_path: Path


class RetrievedChunk(BaseModel):
    """Retrieved chunk details returned to the UI."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    chunk_id: str
    score: float
    text: str


class AskRequest(BaseModel):
    """Question request."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4_000)
    top_k: int = Field(default=4, ge=1, le=12)


class AskResponse(BaseModel):
    """Grounded answer response."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[Citation]
    used_backend: str
    retrieved_chunks: list[RetrievedChunk]
    graph_entities: list[GraphEntity] = Field(default_factory=list)
    graph_relations: list[GraphRelation] = Field(default_factory=list)


class IndexResponse(BaseModel):
    """Index rebuild response."""

    model_config = ConfigDict(extra="forbid")

    status: str
    document_count: int
    chunk_count: int
    used_backend: str


class HealthResponse(BaseModel):
    """Health response."""

    model_config = ConfigDict(extra="forbid")

    status: str
    index: IndexStatus


def retrieved_chunk_from_result(result: SearchResult) -> RetrievedChunk:
    """Convert a search result into an API shape."""
    return RetrievedChunk(
        source_id=result.chunk.source_id,
        chunk_id=result.chunk.chunk_id,
        score=result.score,
        text=result.chunk.text,
    )


def document_chunk_to_search_result(chunk: DocumentChunk, score: float) -> SearchResult:
    """Build a SearchResult from a chunk and score."""
    return SearchResult(chunk=chunk, score=score)
