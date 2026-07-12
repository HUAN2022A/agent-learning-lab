"""LangGraph-based agent runner."""

import json
from dataclasses import dataclass
from typing import Protocol, TypedDict, cast

from config import AgentConfig
from executor import execute_tool_call
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from registry import ToolRegistry, build_default_registry
from schemas import ToolResult

from shared.exceptions import LLMRequestError

SYSTEM_PROMPT = "You are a careful LangGraph agent. Use tools only when helpful."


class ToolCallFunction(Protocol):
    """Function payload from a model tool call."""

    name: str
    arguments: str


class ModelToolCall(Protocol):
    """Minimal model tool call shape used by the graph runner."""

    id: str
    function: ToolCallFunction


class ModelMessage(Protocol):
    """Minimal assistant message shape used by the graph runner."""

    content: str | None
    tool_calls: list[ModelToolCall] | None


class GraphAgentState(TypedDict, total=False):
    """Mutable LangGraph state for one agent run."""

    messages: list[ChatCompletionMessageParam]
    pending_tool_calls: list[ModelToolCall]
    step_count: int
    final_answer: str | None
    stop_reason: str | None
    error: str | None
    trace: list[dict[str, str]]
    last_tool_signature: str | None
    repeated_tool_call_count: int
    consecutive_tool_failures: int


@dataclass(slots=True)
class LangGraphRunResult:
    """Outcome of one LangGraph agent run."""

    ok: bool
    stop_reason: str
    final_answer: str | None
    error: str | None
    step_count: int
    trace: list[dict[str, str]]


class LangGraphAgentRunner:
    """Run an agent loop expressed as a LangGraph state graph."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        client: OpenAI,
        registry: ToolRegistry | None = None,
        enable_checkpointing: bool = False,
    ) -> None:
        """Create a LangGraph agent runner."""
        self._config = config
        self._client = client
        self._registry = registry or build_default_registry()
        self._graph = self._build_graph(enable_checkpointing=enable_checkpointing)

    def run(self, user_input: str, *, thread_id: str = "default") -> LangGraphRunResult:
        """Execute the graph until it reaches a terminal state."""
        if not user_input.strip():
            raise ValueError("user_input must not be empty")
        initial_state: GraphAgentState = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_input},
            ],
            "pending_tool_calls": [],
            "step_count": 0,
            "final_answer": None,
            "stop_reason": None,
            "error": None,
            "trace": [],
            "last_tool_signature": None,
            "repeated_tool_call_count": 0,
            "consecutive_tool_failures": 0,
        }
        final_state = cast(
            GraphAgentState,
            self._graph.invoke(
                initial_state,
                config={"configurable": {"thread_id": thread_id}},
            ),
        )
        stop_reason = final_state.get("stop_reason") or "unknown"
        return LangGraphRunResult(
            ok=stop_reason == "final_answer",
            stop_reason=stop_reason,
            final_answer=final_state.get("final_answer"),
            error=final_state.get("error"),
            step_count=final_state.get("step_count", 0),
            trace=final_state.get("trace", []),
        )

    def _build_graph(
        self, *, enable_checkpointing: bool
    ) -> CompiledStateGraph[GraphAgentState, None, GraphAgentState, GraphAgentState]:
        graph = StateGraph(GraphAgentState)
        graph.add_node("call_model", self._call_model_node)
        graph.add_node("execute_tools", self._execute_tools_node)
        graph.set_entry_point("call_model")
        graph.add_conditional_edges(
            "call_model",
            self._route_after_model,
            {"tools": "execute_tools", "end": END},
        )
        graph.add_conditional_edges(
            "execute_tools",
            self._route_after_tools,
            {"model": "call_model", "end": END},
        )
        if enable_checkpointing:
            return graph.compile(checkpointer=MemorySaver())
        return graph.compile()

    def _call_model_node(self, state: GraphAgentState) -> GraphAgentState:
        step_count = state.get("step_count", 0)
        trace = _add_trace(state, "llm_request", f"step={step_count + 1}")
        if step_count >= self._config.max_steps:
            return {
                **state,
                "trace": _append_trace(trace, "stop", "max steps reached"),
                "stop_reason": "max_steps",
                "error": "The graph agent reached the maximum number of steps.",
                "pending_tool_calls": [],
            }

        try:
            message = self._request_model_message(state["messages"])
        except LLMRequestError as exc:
            return {
                **state,
                "step_count": step_count + 1,
                "trace": _append_trace(trace, "stop", "model error"),
                "stop_reason": "model_error",
                "error": str(exc),
                "pending_tool_calls": [],
            }

        tool_calls = message.tool_calls or []
        trace = _append_trace(trace, "llm_response", f"tool_calls={len(tool_calls)}")
        if not tool_calls:
            answer = message.content.strip() if message.content else ""
            if not answer:
                return {
                    **state,
                    "step_count": step_count + 1,
                    "trace": _append_trace(trace, "stop", "empty final response"),
                    "stop_reason": "empty_final_response",
                    "error": "The model returned an empty final response.",
                    "pending_tool_calls": [],
                }
            return {
                **state,
                "step_count": step_count + 1,
                "trace": _append_trace(trace, "stop", "final answer produced"),
                "stop_reason": "final_answer",
                "final_answer": answer,
                "pending_tool_calls": [],
            }

        messages = [
            *state["messages"],
            _assistant_tool_call_message(message),
        ]
        return {
            **state,
            "messages": messages,
            "pending_tool_calls": tool_calls,
            "step_count": step_count + 1,
            "trace": trace,
        }

    def _execute_tools_node(self, state: GraphAgentState) -> GraphAgentState:
        messages = list(state["messages"])
        trace = list(state.get("trace", []))
        last_signature = state.get("last_tool_signature")
        repeated_count = state.get("repeated_tool_call_count", 0)
        consecutive_failures = state.get("consecutive_tool_failures", 0)

        for tool_call in state.get("pending_tool_calls", []):
            signature = _normalize_tool_signature(tool_call)
            if signature == last_signature:
                repeated_count += 1
            else:
                last_signature = signature
                repeated_count = 1
            if repeated_count >= self._config.repeated_tool_call_limit:
                return {
                    **state,
                    "trace": _append_trace(trace, "stop", f"repeated tool call: {signature}"),
                    "stop_reason": "repeated_tool_call",
                    "error": "The model repeated the same tool call too many times.",
                    "pending_tool_calls": [],
                    "last_tool_signature": last_signature,
                    "repeated_tool_call_count": repeated_count,
                }

            trace = _append_trace(trace, "tool_call", signature)
            result = execute_tool_call(tool_call, self._registry)
            trace = _append_trace(trace, "tool_result", f"{result.tool}: ok={result.ok}")
            messages.append(
                cast(ChatCompletionMessageParam, _tool_result_message(tool_call.id, result))
            )
            if result.ok:
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures >= self._config.max_consecutive_tool_failures:
                    return {
                        **state,
                        "messages": messages,
                        "trace": _append_trace(trace, "stop", "tool failure threshold reached"),
                        "stop_reason": "tool_failures",
                        "error": "Tool execution failed too many times in a row.",
                        "pending_tool_calls": [],
                        "last_tool_signature": last_signature,
                        "repeated_tool_call_count": repeated_count,
                        "consecutive_tool_failures": consecutive_failures,
                    }

        return {
            **state,
            "messages": messages,
            "pending_tool_calls": [],
            "trace": trace,
            "last_tool_signature": last_signature,
            "repeated_tool_call_count": repeated_count,
            "consecutive_tool_failures": consecutive_failures,
        }

    def _route_after_model(self, state: GraphAgentState) -> str:
        if state.get("stop_reason") is not None:
            return "end"
        if state.get("pending_tool_calls"):
            return "tools"
        return "end"

    def _route_after_tools(self, state: GraphAgentState) -> str:
        if state.get("stop_reason") is not None:
            return "end"
        return "model"

    def _request_model_message(self, messages: list[ChatCompletionMessageParam]) -> ModelMessage:
        try:
            request_kwargs: dict[str, object] = {
                "model": self._config.llm_model,
                "messages": messages,
                "tools": self._registry.schemas(),
                "tool_choice": "auto",
            }
            response = self._client.chat.completions.create(**request_kwargs)  # type: ignore[call-overload]
        except Exception as exc:
            raise LLMRequestError("The model request failed.") from exc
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


def _tool_result_message(tool_call_id: str, result: ToolResult) -> dict[str, str]:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": result.model_dump_json(),
    }


def _normalize_tool_signature(tool_call: ModelToolCall) -> str:
    raw_arguments = tool_call.function.arguments.strip()
    try:
        normalized_arguments = json.dumps(
            json.loads(raw_arguments), sort_keys=True, separators=(",", ":")
        )
    except json.JSONDecodeError:
        normalized_arguments = raw_arguments
    return f"{tool_call.function.name}:{normalized_arguments}"


def _add_trace(state: GraphAgentState, event_type: str, message: str) -> list[dict[str, str]]:
    return _append_trace(list(state.get("trace", [])), event_type, message)


def _append_trace(
    trace: list[dict[str, str]], event_type: str, message: str
) -> list[dict[str, str]]:
    return [*trace, {"type": event_type, "message": message}]
