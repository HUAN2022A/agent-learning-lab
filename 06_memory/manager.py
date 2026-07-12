"""High-level memory manager combining short-term and long-term memory."""

from long_term import LongTermMemoryStore
from memory_models import ConversationMessage, MemoryRecord, MemorySearchResult
from short_term import ShortTermMemory


class MemoryManager:
    """Coordinate conversation window and durable recall."""

    def __init__(
        self,
        *,
        short_term: ShortTermMemory | None = None,
        long_term: LongTermMemoryStore | None = None,
    ) -> None:
        """Create a manager from optional memory components."""
        self.short_term = short_term or ShortTermMemory()
        self.long_term = long_term or LongTermMemoryStore()

    def record_turn(self, user_input: str, assistant_output: str) -> list[ConversationMessage]:
        """Record a user/assistant turn in short-term memory."""
        user_message = self.short_term.add_message("user", user_input)
        assistant_message = self.short_term.add_message("assistant", assistant_output)
        return [user_message, assistant_message]

    def remember(
        self,
        content: str,
        *,
        tags: list[str] | None = None,
        salience: float = 0.5,
        metadata: dict[str, str] | None = None,
    ) -> MemoryRecord:
        """Store a durable memory."""
        return self.long_term.add_memory(
            content,
            tags=tags,
            salience=salience,
            metadata=metadata,
        )

    def recall(self, query: str, *, top_k: int = 5) -> list[MemorySearchResult]:
        """Recall durable memories related to a query."""
        return self.long_term.search(query, top_k=top_k)

    def build_prompt_context(self, query: str, *, top_k: int = 5) -> str:
        """Build a compact prompt context from short-term and long-term memory."""
        recent = self.short_term.messages()
        recalled = self.recall(query, top_k=top_k)
        parts: list[str] = []
        if recent:
            parts.append("Recent conversation:")
            parts.extend(f"- {message.role}: {message.content}" for message in recent)
        if recalled:
            parts.append("Relevant long-term memories:")
            parts.extend(
                f"- ({result.score:.3f}) {result.memory.content}"
                for result in recalled
            )
        return "\n".join(parts)
