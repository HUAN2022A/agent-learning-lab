"""Structured trace entries for agent loop debugging and demos."""

from dataclasses import dataclass, field


@dataclass(slots=True)
class TraceEvent:
    """A single trace event emitted by the agent runner."""

    event: str
    detail: str


@dataclass(slots=True)
class AgentTrace:
    """In-memory trace for agent loop execution."""

    events: list[TraceEvent] = field(default_factory=list)

    def add(self, event: str, detail: str) -> None:
        """Append a trace event."""
        self.events.append(TraceEvent(event=event, detail=detail))
