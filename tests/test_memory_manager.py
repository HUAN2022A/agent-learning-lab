"""Tests for the memory manager."""

from manager import MemoryManager
from short_term import ShortTermMemory


def test_memory_manager_records_turn_and_recalls_context() -> None:
    manager = MemoryManager(short_term=ShortTermMemory(max_messages=4))
    manager.record_turn("I want to learn RAG.", "We can start with retrieval.")
    manager.remember("The user is studying RAG and agent memory.", tags=["rag"], salience=0.9)

    context = manager.build_prompt_context("What is the user studying?", top_k=1)

    assert "Recent conversation:" in context
    assert "- user: I want to learn RAG." in context
    assert "Relevant long-term memories:" in context
    assert "agent memory" in context
