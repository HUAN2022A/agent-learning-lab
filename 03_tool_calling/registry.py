"""Tool registry for OpenAI-compatible tool calling."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel
from schemas import CalculatorArgs, DateTimeArgs, ReadTextFileArgs, ToolResult, tool_schema
from tools.calculator import run_calculator
from tools.datetime_tool import get_current_datetime
from tools.file_reader import FileReaderConfig, read_text_file


@dataclass(frozen=True)
class ToolDefinition:
    """Local tool metadata and execution hooks."""

    name: str
    description: str
    args_model: type[BaseModel]
    runner: Callable[[BaseModel], ToolResult]

    def to_openai_tool(self) -> dict[str, Any]:
        """Return this tool as an OpenAI-compatible schema."""
        return tool_schema(self.name, self.description, self.args_model)


class ToolRegistry:
    """Lookup table for locally executable tools."""

    def __init__(self, tools: list[ToolDefinition]) -> None:
        """Create a registry from unique tool definitions."""
        self._tools = {tool.name: tool for tool in tools}

    def get(self, name: str) -> ToolDefinition | None:
        """Return a tool definition by name, if registered."""
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        """Return all registered tool schemas for the model request."""
        return [tool.to_openai_tool() for tool in self._tools.values()]


def build_default_registry(file_reader_config: FileReaderConfig | None = None) -> ToolRegistry:
    """Build the default registry used by demos and tests."""
    resolved_file_config = file_reader_config or FileReaderConfig()
    return ToolRegistry(
        [
            ToolDefinition(
                name="calculator",
                description="Safely evaluate basic arithmetic expressions.",
                args_model=CalculatorArgs,
                runner=lambda args: run_calculator(_ensure_args(args, CalculatorArgs)),
            ),
            ToolDefinition(
                name="get_current_datetime",
                description="Return the current datetime for an IANA timezone.",
                args_model=DateTimeArgs,
                runner=lambda args: get_current_datetime(_ensure_args(args, DateTimeArgs)),
            ),
            ToolDefinition(
                name="read_text_file",
                description="Read a UTF-8 text file from the configured safe directory.",
                args_model=ReadTextFileArgs,
                runner=lambda args: read_text_file(
                    _ensure_args(args, ReadTextFileArgs), resolved_file_config
                ),
            ),
        ]
    )


def _ensure_args[TArgs: BaseModel](args: BaseModel, model: type[TArgs]) -> TArgs:
    if not isinstance(args, model):
        raise TypeError("tool received invalid argument model")
    return args
