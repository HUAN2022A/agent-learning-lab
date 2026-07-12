"""Local vector index for document chunks."""

from pathlib import Path

from chunking import chunk_documents
from embeddings import HashingEmbeddingModel, cosine_similarity
from rag_models import DocumentChunk, IndexedChunk, IndexSnapshot, SearchResult, SourceDocument


class LocalVectorIndex:
    """In-memory vector index with JSON persistence."""

    def __init__(self, embedding_model: HashingEmbeddingModel | None = None) -> None:
        """Create an empty local index."""
        self._embedding_model = embedding_model or HashingEmbeddingModel()
        self._items: list[IndexedChunk] = []

    @property
    def embedding_dimension(self) -> int:
        """Return the embedding vector dimension."""
        return self._embedding_model.dimension

    @property
    def size(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._items)

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Embed and append chunks to the index."""
        embeddings = self._embedding_model.embed_many(chunk.text for chunk in chunks)
        self._items.extend(
            IndexedChunk(chunk=chunk, embedding=embedding)
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        )

    def add_documents(
        self,
        documents: list[SourceDocument],
        *,
        chunk_size: int = 800,
        overlap: int = 120,
    ) -> None:
        """Chunk and add source documents to the index."""
        self.add_chunks(chunk_documents(documents, chunk_size=chunk_size, overlap=overlap))

    def search(self, query: str, *, top_k: int = 4, min_score: float = 0.0) -> list[SearchResult]:
        """Return top ranked chunks for a query."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_embedding = self._embedding_model.embed(query)
        ranked = [
            SearchResult(
                chunk=item.chunk,
                score=cosine_similarity(query_embedding, item.embedding),
            )
            for item in self._items
        ]
        ranked.sort(key=lambda result: result.score, reverse=True)
        return [result for result in ranked if result.score >= min_score][:top_k]

    def save(self, path: Path) -> None:
        """Persist the index to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot = IndexSnapshot(
            embedding_dimension=self.embedding_dimension,
            chunks=self._items,
        )
        path.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "LocalVectorIndex":
        """Load an index from a JSON file."""
        snapshot = IndexSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
        index = cls(HashingEmbeddingModel(dimension=snapshot.embedding_dimension))
        index._items = snapshot.chunks
        return index
