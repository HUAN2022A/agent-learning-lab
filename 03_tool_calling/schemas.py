"""Shared schemas for tool calling."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CalculatorArgs(BaseModel):
    """Arguments for the calculator tool."""

    model_config = ConfigDict(extra="forbid")

    expression: str = Field(min_length=1, max_length=200)


class DateTimeArgs(BaseModel):
    """Arguments for the datetime tool."""

    model_config = ConfigDict(extra="forbid")

    timezone: str = Field(default="UTC", min_length=1, max_length=64)


class ReadTextFileArgs(BaseModel):
    """Arguments for the safe text file reader."""

    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=260)


class ToolResult(BaseModel):
    """Unified tool execution result returned to the model."""

    ok: bool
    tool: str
    data: Any | None = None
    error: str | None = None


def tool_schema(name: str, description: str, parameters: type[BaseModel]) -> dict[str, Any]:
    """Build an OpenAI-compatible tool schema from a Pydantic model."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters.model_json_schema(),
        },
    }
