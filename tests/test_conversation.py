import pytest
from conversation import Conversation


def test_add_user_and_assistant_messages() -> None:
    conversation = Conversation("Be helpful.")

    conversation.add_user_message("Hello")
    conversation.add_assistant_message("Hi there")

    assert conversation.get_messages() == [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]


def test_clear_preserves_system_prompt() -> None:
    conversation = Conversation("Keep this prompt.")
    conversation.add_user_message("Temporary message")

    conversation.clear()

    assert conversation.get_messages() == [{"role": "system", "content": "Keep this prompt."}]


def test_history_limit_keeps_system_and_most_recent_messages() -> None:
    conversation = Conversation("System", max_history_messages=3)

    conversation.add_user_message("one")
    conversation.add_assistant_message("two")
    conversation.add_user_message("three")
    conversation.add_assistant_message("four")

    assert conversation.get_messages() == [
        {"role": "system", "content": "System"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
        {"role": "assistant", "content": "four"},
    ]


def test_empty_message_is_rejected() -> None:
    conversation = Conversation("System")

    with pytest.raises(ValueError, match="must not be empty"):
        conversation.add_user_message("   ")
