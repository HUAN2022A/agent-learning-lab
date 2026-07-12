"""Tests for short-term memory."""

import pytest
from short_term import ShortTermMemory


def test_short_term_memory_keeps_recent_messages() -> None:
    memory = ShortTermMemory(max_messages=2)

    memory.add_message("user", "first")
    memory.add_message("assistant", "second")
    memory.add_message("user", "third")

    messages = memory.messages()
    assert [message.content for message in messages] == ["second", "third"]
    assert memory.as_chat_messages() == [
        {"role": "assistant", "content": "second"},
        {"role": "user", "content": "third"},
    ]


def test_short_term_memory_rejects_empty_content() -> None:
    memory = ShortTermMemory()

    with pytest.raises(ValueError, match="content"):
        memory.add_message("user", " ")
