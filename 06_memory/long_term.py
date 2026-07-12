"""Persistent long-term memory store."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from embeddings import HashingEmbeddingModel, cosine_similarity
from memory_models import MemoryRecord, MemorySearchResult, MemorySnapshot


class LongTermMemoryStore:
    """JSON-backed long-term memory store with vector recall."""

    def __init__(self, embedding_model: HashingEmbeddingModel | None = None) -> None:
        """Create an empty long-term memory store."""
        self._embedding_model = embedding_model or HashingEmbeddingModel()
        self._records: dict[str, MemoryRecord] = {}

    @property
    def size(self) -> int:
        """Return the number of stored memories."""
        return len(self._records)

    @property
    def embedding_dimension(self) -> int:
        """Return the embedding vector dimension used for recall."""
        return self._embedding_model.dimension

    def add_memory(
        self,
        content: str,
        *,
        tags: list[str] | None = None,
        salience: float = 0.5,
        metadata: dict[str, str] | None = None,
    ) -> MemoryRecord:
        """Persist a new memory record."""
        if not content.strip():
            raise ValueError("content must not be empty")
        now = datetime.now(UTC)
        record = MemoryRecord(
            memory_id=uuid4().hex,
            content=content.strip(),
            tags=tags or [],
            salience=salience,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )
        self._records[record.memory_id] = record
        return record

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        tags: list[str] | None = None,
        salience: float | None = None,
        metadata: dict[str, str] | None = None,
    ) -> MemoryRecord:
        """Update an existing memory record."""
        record = self._records.get(memory_id)
        if record is None:
            raise KeyError(memory_id)
        updates: dict[str, object] = {"updated_at": datetime.now(UTC)}
        if content is not None:
            if not content.strip():
                raise ValueError("content must not be empty")
            updates["content"] = content.strip()
        if tags is not None:
            updates["tags"] = tags
        if salience is not None:
            updates["salience"] = salience
        if metadata is not None:
            updates["metadata"] = metadata
        updated = record.model_copy(update=updates)
        MemoryRecord.model_validate(updated.model_dump())
        self._records[memory_id] = updated
        return updated

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory record if it exists."""
        return self._records.pop(memory_id, None) is not None

    def get(self, memory_id: str) -> MemoryRecord | None:
        """Return one memory by id."""
        return self._records.get(memory_id)

    def list_memories(self) -> list[MemoryRecord]:
        """Return memories ordered by creation time."""
        return sorted(self._records.values(), key=lambda record: record.created_at)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[MemorySearchResult]:
        """Recall memories relevant to a query."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_embedding = self._embedding_model.embed(query)
        ranked = [
            MemorySearchResult(
                memory=record,
                score=cosine_similarity(query_embedding, self._embed_record(record)),
            )
            for record in self._records.values()
        ]
        ranked.sort(
            key=lambda result: (result.score, result.memory.salience, result.memory.updated_at),
            reverse=True,
        )
        return [result for result in ranked if result.score >= min_score][:top_k]

    def cleanup(self, *, min_salience: float = 0.0, max_records: int | None = None) -> int:
        """Remove low-value memories and enforce an optional maximum record count."""
        if min_salience < 0 or min_salience > 1:
            raise ValueError("min_salience must be between 0 and 1")
        removed = 0
        for memory_id, record in list(self._records.items()):
            if record.salience < min_salience:
                del self._records[memory_id]
                removed += 1

        if max_records is not None:
            if max_records < 0:
                raise ValueError("max_records must not be negative")
            extra_count = max(0, len(self._records) - max_records)
            if extra_count:
                removable = sorted(
                    self._records.values(),
                    key=lambda record: (record.salience, record.updated_at),
                )
                for record in removable[:extra_count]:
                    del self._records[record.memory_id]
                    removed += 1
        return removed

    def save(self, path: Path) -> None:
        """Persist all memories to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot = MemorySnapshot(
            embedding_dimension=self.embedding_dimension,
            records=self.list_memories(),
        )
        path.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "LongTermMemoryStore":
        """Load memories from a JSON snapshot."""
        snapshot = MemorySnapshot.model_validate_json(path.read_text(encoding="utf-8"))
        store = cls(HashingEmbeddingModel(dimension=snapshot.embedding_dimension))
        store._records = {record.memory_id: record for record in snapshot.records}
        return store

    def _embed_record(self, record: MemoryRecord) -> list[float]:
        searchable = " ".join([record.content, *record.tags, *record.metadata.values()])
        return self._embedding_model.embed(searchable)
