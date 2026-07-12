"""Short-term conversation memory."""

from datetime import UTC, datetime

from memory_models import ConversationMessage, MemoryRole


class ShortTermMemory:
    """Bounded in-process memory for recent conversation messages."""

    def __init__(self, *, max_messages: int = 20) -> None:
        """Create an empty short-term memory window."""
        if max_messages <= 0:
            raise ValueError("max_messages must be positive")
        self._max_messages = max_messages
        self._messages: list[ConversationMessage] = []

    @property
    def max_messages(self) -> int:
        """Return the configured message window size."""
        return self._max_messages

    def add_message(self, role: MemoryRole, content: str) -> ConversationMessage:
        """Append a message and evict oldest messages beyond the window."""
        if not content.strip():
            raise ValueError("content must not be empty")
        message = ConversationMessage(
            role=role,
            content=content.strip(),
            created_at=datetime.now(UTC),
        )
        self._messages.append(message)
        if len(self._messages) > self._max_messages:
            self._messages = self._messages[-self._max_messages :]
        return message

    def messages(self) -> list[ConversationMessage]:
        """Return a copy of retained messages."""
        return list(self._messages)

    def clear(self) -> None:
        """Forget all short-term messages."""
        self._messages.clear()

    def as_chat_messages(self) -> list[dict[str, str]]:
        """Return messages in a Chat Completions-compatible shape."""
        return [
            {"role": message.role, "content": message.content}
            for message in self._messages
        ]
