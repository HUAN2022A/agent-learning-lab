"""Pydantic models for structured output examples."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StructuredChatAnswer(BaseModel):
    """A validated answer shape returned by structured chat examples."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    category: Literal["knowledge", "calculation", "coding", "other"]
    confidence: float = Field(ge=0, le=1)
    need_tool: bool
    reason: str | None

    @model_validator(mode="after")
    def require_reason_when_tool_is_needed(self) -> "StructuredChatAnswer":
        """Require a reason when the answer says a tool is needed."""
        if self.need_tool and (self.reason is None or not self.reason.strip()):
            raise ValueError("reason is required when need_tool is true")
        return self
