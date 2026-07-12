"""Pydantic request and response models for the FastAPI service."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Health check response."""

    model_config = ConfigDict(extra="forbid")

    status: str
    service: str
    model: str


class ChatRequest(BaseModel):
    """Chat request accepted by the agent API."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4_000)
    thread_id: str = Field(default="default", min_length=1, max_length=120)

    @field_validator("message", "thread_id")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        """Reject strings that contain only whitespace."""
        if not value.strip():
            raise ValueError("value must not be blank")
        return value.strip()


class TraceEventResponse(BaseModel):
    """Trace event returned by the API."""

    model_config = ConfigDict(extra="forbid")

    type: str
    message: str


class ChatResponse(BaseModel):
    """Chat response returned by the agent API."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    stop_reason: str
    answer: str | None
    error: str | None
    step_count: int
    trace: list[TraceEventResponse]
