"""Index build, persistence, and retrieval for the knowledge QA app."""

from pathlib import Path

from chunking import chunk_documents
from embeddings import cosine_similarity
from rag_models import IndexedChunk, SearchResult, SourceDocument

from knowledge_qa_app.document_loader import load_documents
from knowledge_qa_app.embedding_backends import EmbeddingModel, build_embedding_model
from knowledge_qa_app.graph_builder import build_knowledge_graph
from knowledge_qa_app.models import (
    DocumentFingerprint,
    IndexStatus,
    KnowledgeIndexSnapshot,
)
from shared.config import Settings


class KnowledgeIndexStore:
    """Build and query a persisted local knowledge index."""

    def __init__(
        self,
        settings: Settings,
        *,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        """Create an index store."""
        self._settings = settings
        self._embedding_model = embedding_model

    @property
    def docs_dir(self) -> Path:
        """Return configured document directory."""
        return self._settings.knowledge_docs_dir

    @property
    def index_path(self) -> Path:
        """Return configured index snapshot path."""
        return self._settings.knowledge_index_path

    def status(self) -> IndexStatus:
        """Return current index status."""
        snapshot = self.load_snapshot()
        current_docs = self._current_fingerprints()
        return IndexStatus(
            exists=snapshot is not None,
            stale=snapshot is None or _fingerprints_changed(snapshot.documents, current_docs),
            document_count=len(snapshot.documents) if snapshot is not None else len(current_docs),
            chunk_count=len(snapshot.chunks) if snapshot is not None else 0,
            entity_count=len(snapshot.graph.entities) if snapshot is not None else 0,
            relation_count=len(snapshot.graph.relations) if snapshot is not None else 0,
            used_backend=snapshot.embedding_backend if snapshot is not None else None,
            docs_dir=self.docs_dir,
            index_path=self.index_path,
        )

    def rebuild(self) -> KnowledgeIndexSnapshot:
        """Rebuild and persist the index from configured documents."""
        documents = load_documents(self.docs_dir)
        source_documents = [
            SourceDocument(
                source_id=document.source_id,
                text=document.text,
                metadata={"path": document.fingerprint.path},
            )
            for document in documents
        ]
        chunks = chunk_documents(source_documents)
        embedding_model = self._embedding_model or build_embedding_model(self._settings)
        embeddings = embedding_model.embed_many(chunk.text for chunk in chunks)
        indexed_chunks = [
            IndexedChunk(chunk=chunk, embedding=embedding)
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]
        snapshot = KnowledgeIndexSnapshot(
            embedding_backend=embedding_model.backend_name,
            embedding_model=embedding_model.model_name,
            embedding_dimension=embedding_model.dimension,
            documents=[document.fingerprint for document in documents],
            chunks=indexed_chunks,
            graph=build_knowledge_graph(chunks),
        )
        self.save_snapshot(snapshot)
        return snapshot

    def ensure_current(self) -> KnowledgeIndexSnapshot:
        """Load a fresh index, rebuilding it when missing or stale."""
        snapshot = self.load_snapshot()
        if snapshot is None:
            return self.rebuild()
        current_docs = self._current_fingerprints()
        if _fingerprints_changed(snapshot.documents, current_docs):
            return self.rebuild()
        return snapshot

    def search(
        self,
        question: str,
        *,
        top_k: int,
        min_score: float = 0.05,
    ) -> tuple[KnowledgeIndexSnapshot, list[SearchResult]]:
        """Search the current index."""
        if not question.strip():
            raise ValueError("question must not be empty")
        snapshot = self.ensure_current()
        if not snapshot.chunks:
            return snapshot, []

        embedding_model = self._embedding_model or build_embedding_model(self._settings)
        if _embedding_changed(snapshot, embedding_model):
            snapshot = self.rebuild()
        query_embedding = embedding_model.embed(question)
        ranked = [
            SearchResult(
                chunk=item.chunk,
                score=cosine_similarity(query_embedding, item.embedding),
            )
            for item in snapshot.chunks
        ]
        ranked.sort(key=lambda result: result.score, reverse=True)
        return snapshot, [result for result in ranked if result.score >= min_score][:top_k]

    def load_snapshot(self) -> KnowledgeIndexSnapshot | None:
        """Load the persisted index snapshot if it exists."""
        if not self.index_path.exists():
            return None
        return KnowledgeIndexSnapshot.model_validate_json(
            self.index_path.read_text(encoding="utf-8")
        )

    def save_snapshot(self, snapshot: KnowledgeIndexSnapshot) -> None:
        """Persist an index snapshot."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")

    def _current_fingerprints(self) -> list[DocumentFingerprint]:
        return [document.fingerprint for document in load_documents(self.docs_dir)]


def _fingerprints_changed(
    previous: list[DocumentFingerprint],
    current: list[DocumentFingerprint],
) -> bool:
    previous_by_source = {item.source_id: item for item in previous}
    current_by_source = {item.source_id: item for item in current}
    return previous_by_source != current_by_source


def _embedding_changed(snapshot: KnowledgeIndexSnapshot, embedding_model: EmbeddingModel) -> bool:
    return (
        snapshot.embedding_backend != embedding_model.backend_name
        or snapshot.embedding_model != embedding_model.model_name
        or snapshot.embedding_dimension != embedding_model.dimension
    )
