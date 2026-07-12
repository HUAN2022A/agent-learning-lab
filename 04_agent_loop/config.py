"""Configuration for the multi-step agent loop."""

from pydantic import Field

from shared.config import Settings


class AgentConfig(Settings):
    """Settings specific to the agent loop runner."""

    max_steps: int = Field(default=6, ge=1, le=20)
    agent_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    tool_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    max_consecutive_tool_failures: int = Field(default=2, ge=1, le=10)
    repeated_tool_call_limit: int = Field(default=2, ge=2, le=10)
