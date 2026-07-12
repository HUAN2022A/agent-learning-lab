"""Runtime state for the multi-step agent loop."""

from dataclasses import dataclass, field
from typing import Literal, TypedDict


class AgentMessage(TypedDict):
    """Message shape used by the agent loop."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None
    tool_call_id: str | None
    tool_calls: list[dict[str, object]] | None


@dataclass(slots=True)
class AgentState:
    """Mutable agent runtime state."""

    messages: list[AgentMessage] = field(default_factory=list)
    step_count: int = 0
    consecutive_tool_failures: int = 0
    repeated_tool_call_count: int = 0
    last_tool_signature: str | None = None
    finished: bool = False
    stop_reason: str | None = None
    final_answer: str | None = None
