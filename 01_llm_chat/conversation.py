"""Conversation history management for the basic chat module."""

from typing import Literal, TypedDict


class Message(TypedDict):
    """A text message accepted by the Chat Completions API."""

    role: Literal["system", "user", "assistant"]
    content: str


class Conversation:
    """Maintain a bounded message history while preserving the system prompt."""

    def __init__(self, system_prompt: str, max_history_messages: int = 20) -> None:
        """Initialize the conversation with a prompt and bounded history."""
        if not system_prompt.strip():
            raise ValueError("system_prompt must not be empty")
        if max_history_messages < 1:
            raise ValueError("max_history_messages must be at least 1")

        self._system_prompt = system_prompt.strip()
        self._max_history_messages = max_history_messages
        self._messages: list[Message] = []
        self.clear()

    def add_user_message(self, content: str) -> None:
        """Append a non-empty user message and enforce the history limit."""
        self._add_message("user", content)

    def add_assistant_message(self, content: str) -> None:
        """Append a non-empty assistant message and enforce the history limit."""
        self._add_message("assistant", content)

    def clear(self) -> None:
        """Remove all conversation turns while preserving the system prompt."""
        self._messages = [{"role": "system", "content": self._system_prompt}]

    def get_messages(self) -> list[Message]:
        """Return a copy of the messages to send to the model."""
        return [message.copy() for message in self._messages]

    def _add_message(self, role: Literal["user", "assistant"], content: str) -> None:
        normalized_content = content.strip()
        if not normalized_content:
            raise ValueError("message content must not be empty")

        self._messages.append({"role": role, "content": normalized_content})
        overflow = len(self._messages) - 1 - self._max_history_messages
        if overflow > 0:
            del self._messages[1 : overflow + 1]
