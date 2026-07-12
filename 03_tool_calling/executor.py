"""Execute model tool calls and complete a one-turn tool calling flow."""

import json
from typing import Any, Protocol, cast

from openai import APIConnectionError, APIError, APITimeoutError, AuthenticationError, OpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import ValidationError
from registry import ToolRegistry, build_default_registry
from schemas import ToolResult

from shared.client import build_client
from shared.config import Settings, get_settings
from shared.exceptions import LLMRequestError

SYSTEM_PROMPT = "You may call local tools when needed, then answer the user clearly."


class ToolCallFunction(Protocol):
    """Function payload from a model tool call."""

    name: str
    arguments: str


class ModelToolCall(Protocol):
    """Minimal model tool call shape used by the executor."""

    id: str
    function: ToolCallFunction


class ModelMessage(Protocol):
    """Minimal assistant message shape used by the executor."""

    content: str | None
    tool_calls: list[ModelToolCall] | None


def execute_tool_call(tool_call: ModelToolCall, registry: ToolRegistry) -> ToolResult:
    """Validate and execute one model tool call."""
    tool_name = str(tool_call.function.name)
    tool = registry.get(tool_name)
    if tool is None:
        return ToolResult(ok=False, tool=tool_name, error="unknown tool")

    try:
        raw_arguments = tool_call.function.arguments or "{}"
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return ToolResult(ok=False, tool=tool_name, error="malformed tool arguments json")

    try:
        parsed_args = tool.args_model.model_validate(arguments)
    except ValidationError as exc:
        return ToolResult(ok=False, tool=tool_name, error=_summarize_validation_error(exc))

    try:
        return tool.runner(parsed_args)
    except Exception:
        return ToolResult(ok=False, tool=tool_name, error="tool execution failed")


def tool_result_message(tool_call_id: str, result: ToolResult) -> dict[str, str]:
    """Serialize a tool result as a Chat Completions tool message."""
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": result.model_dump_json(),
    }


def run_tool_calling_turn(
    user_input: str,
    *,
    client: OpenAI | None = None,
    settings: Settings | None = None,
    registry: ToolRegistry | None = None,
) -> str:
    """Run one user turn that may include model tool calls and a final answer."""
    if not user_input.strip():
        raise ValueError("user_input must not be empty")

    resolved_settings = settings or get_settings()
    resolved_client = client or build_client(resolved_settings)
    resolved_registry = registry or build_default_registry()
    messages = cast(
        list[ChatCompletionMessageParam],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ],
    )

    first_message = _create_chat_completion(
        resolved_client,
        resolved_settings,
        messages,
        tools=resolved_registry.schemas(),
    )
    tool_calls = getattr(first_message, "tool_calls", None)
    if not tool_calls:
        content = getattr(first_message, "content", None)
        if content is None or not str(content).strip():
            raise LLMRequestError("The model returned an empty response.")
        return str(content).strip()

    messages.append(_assistant_tool_call_message(first_message))
    for tool_call in tool_calls:
        result = execute_tool_call(tool_call, resolved_registry)
        messages.append(cast(ChatCompletionMessageParam, tool_result_message(tool_call.id, result)))

    final_message = _create_chat_completion(
        resolved_client, resolved_settings, messages, tools=None
    )
    final_content = getattr(final_message, "content", None)
    if final_content is None or not str(final_content).strip():
        raise LLMRequestError("The model returned an empty final response after tool execution.")
    return str(final_content).strip()


def _create_chat_completion(
    client: OpenAI,
    settings: Settings,
    messages: list[ChatCompletionMessageParam],
    *,
    tools: list[dict[str, Any]] | None,
) -> ModelMessage:
    try:
        request_kwargs: dict[str, Any] = {"model": settings.llm_model, "messages": messages}
        if tools is not None:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = "auto"
        response = client.chat.completions.create(**request_kwargs)
    except APITimeoutError as exc:
        raise LLMRequestError("The LLM request timed out. Please try again.") from exc
    except AuthenticationError as exc:
        raise LLMRequestError("LLM authentication failed. Check LLM_API_KEY.") from exc
    except APIConnectionError as exc:
        raise LLMRequestError(
            "Could not connect to the LLM service. Check LLM_BASE_URL and your network."
        ) from exc
    except APIError as exc:
        raise LLMRequestError("The LLM service returned an API error.") from exc
    except Exception as exc:
        raise LLMRequestError("An unexpected error occurred during tool calling.") from exc
    return cast(ModelMessage, response.choices[0].message)


def _assistant_tool_call_message(message: ModelMessage) -> ChatCompletionMessageParam:
    return cast(
        ChatCompletionMessageParam,
        {
            "role": "assistant",
            "content": message.content,
            "tool_calls": message.tool_calls,
        },
    )


def _summarize_validation_error(exc: ValidationError) -> str:
    summaries: list[str] = []
    for error in exc.errors(include_input=False):
        location = ".".join(str(part) for part in error["loc"]) or "arguments"
        summaries.append(f"{location}: {error['type']}")
    return "invalid tool arguments: " + "; ".join(summaries)
