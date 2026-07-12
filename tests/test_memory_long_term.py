"""Tests for long-term memory."""

from pathlib import Path

import pytest
from long_term import LongTermMemoryStore


def test_long_term_memory_searches_relevant_records() -> None:
    store = LongTermMemoryStore()
    store.add_memory("The user prefers concise Python examples.", tags=["python"], salience=0.9)
    store.add_memory("The deployment target is Vercel.", tags=["deployment"], salience=0.4)

    results = store.search("Python code examples", top_k=1)

    assert results[0].memory.content == "The user prefers concise Python examples."
    assert results[0].score > 0


def test_long_term_memory_persists_and_loads(tmp_path: Path) -> None:
    path = tmp_path / "memory.json"
    store = LongTermMemoryStore()
    record = store.add_memory("Remember the user likes RAG demos.", tags=["rag"])

    store.save(path)
    loaded = LongTermMemoryStore.load(path)

    assert loaded.size == 1
    assert loaded.get(record.memory_id) is not None
    assert loaded.search("RAG", top_k=1)[0].memory.memory_id == record.memory_id


def test_long_term_memory_updates_and_deletes() -> None:
    store = LongTermMemoryStore()
    record = store.add_memory("Old preference", salience=0.2)

    updated = store.update_memory(record.memory_id, content="New preference", salience=0.8)
    deleted = store.delete_memory(record.memory_id)

    assert updated.content == "New preference"
    assert updated.salience == 0.8
    assert deleted is True
    assert store.size == 0


def test_long_term_memory_cleanup_removes_low_salience() -> None:
    store = LongTermMemoryStore()
    store.add_memory("Low value memory", salience=0.1)
    store.add_memory("High value memory", salience=0.9)

    removed = store.cleanup(min_salience=0.5)

    assert removed == 1
    assert store.size == 1
    assert store.list_memories()[0].content == "High value memory"


def test_long_term_memory_rejects_missing_update() -> None:
    store = LongTermMemoryStore()

    with pytest.raises(KeyError):
        store.update_memory("missing", content="nope")
