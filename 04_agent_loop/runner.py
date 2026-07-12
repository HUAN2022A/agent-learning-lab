"""Multi-step agent loop runner built on top of tool calling."""

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from trace import AgentTrace
from typing import Protocol, TypeVar, cast

from config import AgentConfig
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from registry import ToolRegistry, build_default_registry
from schemas import ToolResult
from state import AgentState

from shared.exceptions import LLMRequestError

SYSTEM_PROMPT = "You are a careful agent. Use tools only when helpful and answer clearly."
TResult = TypeVar("TResult")


class ToolCallFunction(Protocol):
    """Function payload from a model tool call."""

    name: str
    arguments: str


class ModelToolCall(Protocol):
    """Minimal tool call shape used by the agent loop."""

    id: str
    function: ToolCallFunction


class ModelMessage(Protocol):
    """Minimal assistant message shape used by the agent loop."""

    content: str | None
    tool_calls: list[ModelToolCall] | None


@dataclass(slots=True)
class StepResult:
    """Outcome of one agent run."""

    ok: bool
    stop_reason: str
    final_answer: str | None
    error: str | None
    step_count: int
    trace: AgentTrace


class AgentRunner:
    """Run a bounded multi-step agent loop with tool execution and tracing."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        client: OpenAI,
        registry: ToolRegistry | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        """Create a runner with dependency-injected client and registry."""
        self._config = config
        self._client = client
        self._registry = registry or build_default_registry()
        self._cancel_check = cancel_check or (lambda: False)

    def run(self, user_input: str) -> StepResult:
        """Execute the agent loop until it answers or a stop condition occurs."""
        if not user_input.strip():
            raise ValueError("user_input must not be empty")

        state_messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ]
        trace = AgentTrace()
        state = AgentState()
        started_at = time.monotonic()

        while True:
            if self._cancel_check():
                trace.add("stop", "user cancelled the run")
                return StepResult(
                    ok=False,
                    stop_reason="user_cancelled",
                    final_answer=None,
                    error="The run was cancelled by the user.",
                    step_count=state.step_count,
                    trace=trace,
                )

            elapsed = time.monotonic() - started_at
            if elapsed >= self._config.agent_timeout_seconds:
                trace.add("stop", "agent total timeout reached")
                return StepResult(
                    ok=False,
                    stop_reason="agent_timeout",
                    final_answer=None,
                    error="The agent exceeded its total timeout.",
                    step_count=state.step_count,
                    trace=trace,
                )

            if state.step_count >= self._config.max_steps:
                trace.add("stop", "max steps reached")
                return StepResult(
                    ok=False,
                    stop_reason="max_steps",
                    final_answer=None,
                    error="The agent reached the maximum number of steps.",
                    step_count=state.step_count,
                    trace=trace,
                )

            state.step_count += 1
            trace.add("llm_request", f"step={state.step_count}")
            try:
                message = self._request_model_message(state_messages, started_at)
            except LLMRequestError as exc:
                stop_reason = _stop_reason_from_error(str(exc), default="model_error")
                trace.add("stop", stop_reason)
                return StepResult(
                    ok=False,
                    stop_reason=stop_reason,
                    final_answer=None,
                    error=str(exc),
                    step_count=state.step_count,
                    trace=trace,
                )
            trace.add(
                "llm_response",
                "tool_calls=" + str(len(message.tool_calls or [])),
            )

            if not message.tool_calls:
                answer = message.content.strip() if message.content else ""
                if not answer:
                    trace.add("stop", "empty final response")
                    return StepResult(
                        ok=False,
                        stop_reason="empty_final_response",
                        final_answer=None,
                        error="The model returned an empty final response.",
                        step_count=state.step_count,
                        trace=trace,
                    )
                trace.add("stop", "final answer produced")
                return StepResult(
                    ok=True,
                    stop_reason="final_answer",
                    final_answer=answer,
                    error=None,
                    step_count=state.step_count,
                    trace=trace,
                )

            state_messages.append(self._assistant_tool_call_message(message))
            for tool_call in message.tool_calls:
                normalized_signature = self._normalize_tool_signature(tool_call)
                if normalized_signature == state.last_tool_signature:
                    state.repeated_tool_call_count += 1
                else:
                    state.last_tool_signature = normalized_signature
                    state.repeated_tool_call_count = 1

                if state.repeated_tool_call_count >= self._config.repeated_tool_call_limit:
                    trace.add("stop", f"repeated tool call detected: {normalized_signature}")
                    return StepResult(
                        ok=False,
                        stop_reason="repeated_tool_call",
                        final_answer=None,
                        error="The model repeated the same tool call too many times.",
                        step_count=state.step_count,
                        trace=trace,
                    )

                trace.add("tool_call", normalized_signature)
                try:
                    result = self._run_tool_call(tool_call, started_at)
                except LLMRequestError as exc:
                    stop_reason = _stop_reason_from_error(str(exc), default="tool_error")
                    trace.add("stop", stop_reason)
                    return StepResult(
                        ok=False,
                        stop_reason=stop_reason,
                        final_answer=None,
                        error=str(exc),
                        step_count=state.step_count,
                        trace=trace,
                    )
                trace.add("tool_result", f"{result.tool}: ok={result.ok}")
                state_messages.append(
                    cast(
                        ChatCompletionMessageParam,
                        self._tool_result_message(tool_call.id, result),
                    )
                )
                if result.ok:
                    state.consecutive_tool_failures = 0
                else:
                    state.consecutive_tool_failures += 1
                    if (
                        state.consecutive_tool_failures
                        >= self._config.max_consecutive_tool_failures
                    ):
                        trace.add("stop", "tool failure threshold reached")
                        return StepResult(
                            ok=False,
                            stop_reason="tool_failures",
                            final_answer=None,
                            error="Tool execution failed too many times in a row.",
                            step_count=state.step_count,
                            trace=trace,
                        )

    def _request_model_message(
        self, messages: list[ChatCompletionMessageParam], started_at: float
    ) -> ModelMessage:
        remaining_total = self._remaining_agent_time(started_at)
        timeout = min(self._config.llm_timeout_seconds, remaining_total)

        def request_model() -> object:
            request_kwargs: dict[str, object] = {
                "model": self._config.llm_model,
                "messages": messages,
                "tools": self._registry.schemas(),
                "tool_choice": "auto",
            }
            return self._client.chat.completions.create(**request_kwargs)  # type: ignore[call-overload]

        response = self._call_with_timeout(request_model, timeout, "model request", remaining_total)
        return cast(ModelMessage, response.choices[0].message)  # type: ignore[attr-defined]

    def _run_tool_call(self, tool_call: ModelToolCall, started_at: float) -> ToolResult:
        from executor import execute_tool_call

        remaining_total = self._remaining_agent_time(started_at)
        timeout = min(self._config.tool_timeout_seconds, remaining_total)
        return self._call_with_timeout(
            lambda: execute_tool_call(tool_call, self._registry),
            timeout,
            "tool execution",
            remaining_total,
        )

    def _call_with_timeout(
        self,
        func: Callable[[], TResult],
        timeout_seconds: float,
        label: str,
        remaining_total: float,
    ) -> TResult:
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(func)
        try:
            return future.result(timeout=max(timeout_seconds, 0.001))
        except FutureTimeoutError as exc:
            future.cancel()
            if timeout_seconds >= remaining_total:
                raise LLMRequestError("The agent exceeded its total timeout.") from exc
            if label == "model request":
                raise LLMRequestError("The model request timed out.") from exc
            raise LLMRequestError("The tool execution timed out.") from exc
        except Exception as exc:
            if label == "model request":
                raise LLMRequestError("The model request failed.") from exc
            raise LLMRequestError("The tool execution failed unexpectedly.") from exc
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _remaining_agent_time(self, started_at: float) -> float:
        return self._config.agent_timeout_seconds - (time.monotonic() - started_at)

    def _assistant_tool_call_message(self, message: ModelMessage) -> ChatCompletionMessageParam:
        return cast(
            ChatCompletionMessageParam,
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": message.tool_calls,
            },
        )

    def _tool_result_message(self, tool_call_id: str, result: ToolResult) -> dict[str, str]:
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": result.model_dump_json(),
        }

    def _normalize_tool_signature(self, tool_call: ModelToolCall) -> str:
        raw_arguments = tool_call.function.arguments.strip()
        try:
            normalized_arguments = json.dumps(
                json.loads(raw_arguments), sort_keys=True, separators=(",", ":")
            )
        except json.JSONDecodeError:
            normalized_arguments = raw_arguments
        return f"{tool_call.function.name}:{normalized_arguments}"


def _stop_reason_from_error(message: str, *, default: str) -> str:
    if "agent exceeded" in message:
        return "agent_timeout"
    if "model request timed out" in message:
        return "model_timeout"
    if "tool execution timed out" in message:
        return "tool_timeout"
    return default
