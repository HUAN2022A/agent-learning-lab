"""Tests for the LangGraph agent runner."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from config import AgentConfig
from graph_runner import LangGraphAgentRunner
from pydantic import BaseModel
from registry import ToolDefinition, ToolRegistry
from schemas import ToolResult


def _tool_call(name: str, arguments: str, call_id: str = "call_1") -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def _message(
    content: str | None, tool_calls: list[SimpleNamespace] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _response(message: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _config(
    *,
    max_steps: int = 6,
    repeated_tool_call_limit: int = 2,
    llm_timeout_seconds: float = 30.0,
    tool_timeout_seconds: float = 10.0,
    agent_timeout_seconds: float = 60.0,
) -> AgentConfig:
    return AgentConfig(
        llm_api_key="test",
        max_steps=max_steps,
        repeated_tool_call_limit=repeated_tool_call_limit,
        llm_timeout_seconds=llm_timeout_seconds,
        tool_timeout_seconds=tool_timeout_seconds,
        agent_timeout_seconds=agent_timeout_seconds,
    )


def test_langgraph_runner_direct_answer() -> None:
    client = MagicMock()
    client.chat.completions.create.return_value = _response(_message("Done."))
    runner = LangGraphAgentRunner(_config(), client=client)

    result = runner.run("Answer directly.")

    assert result.ok is True
    assert result.stop_reason == "final_answer"
    assert result.final_answer == "Done."
    assert result.step_count == 1


def test_langgraph_runner_tool_call_then_answer() -> None:
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _response(_message(None, [_tool_call("calculator", '{"expression": "2+3"}')])),
        _response(_message("2 + 3 = 5.")),
    ]
    runner = LangGraphAgentRunner(_config(), client=client)

    result = runner.run("Calculate 2+3.")

    assert result.ok is True
    assert result.final_answer == "2 + 3 = 5."
    assert result.step_count == 2
    assert any(event["type"] == "tool_result" for event in result.trace)


def test_langgraph_runner_streams_trace_before_final() -> None:
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _response(_message(None, [_tool_call("calculator", '{"expression": "2+3"}')])),
        _response(_message("2 + 3 = 5.")),
    ]
    runner = LangGraphAgentRunner(_config(), client=client)

    events = list(runner.stream_events("Calculate 2+3."))

    assert events[0]["event"] == "start"
    assert any(event["event"] == "trace" for event in events[1:-1])
    assert events[-1]["event"] == "final"
    assert events[-1]["data"]["answer"] == "2 + 3 = 5."  # type: ignore[index]


def test_langgraph_runner_stops_at_max_steps() -> None:
    client = MagicMock()
    client.chat.completions.create.return_value = _response(
        _message(None, [_tool_call("calculator", '{"expression": "1+1"}')])
    )
    runner = LangGraphAgentRunner(_config(max_steps=1), client=client)

    result = runner.run("Loop.")

    assert result.ok is False
    assert result.stop_reason == "max_steps"
    assert result.step_count == 1


def test_langgraph_runner_stops_repeated_tool_call() -> None:
    client = MagicMock()
    client.chat.completions.create.return_value = _response(
        _message(None, [_tool_call("calculator", '{"expression": "1+1"}')])
    )
    runner = LangGraphAgentRunner(_config(repeated_tool_call_limit=2), client=client)

    result = runner.run("Repeat.")

    assert result.ok is False
    assert result.stop_reason == "repeated_tool_call"


def test_langgraph_runner_stops_on_model_timeout() -> None:
    client = MagicMock()

    def slow_response(**_: object) -> SimpleNamespace:
        time.sleep(0.1)
        return _response(_message("too late"))

    client.chat.completions.create.side_effect = slow_response
    runner = LangGraphAgentRunner(_config(llm_timeout_seconds=0.01), client=client)

    result = runner.run("Slow model.")

    assert result.ok is False
    assert result.stop_reason == "model_timeout"


class SlowArgs(BaseModel):
    """Arguments for a slow test tool."""


def _slow_tool(_: BaseModel) -> ToolResult:
    time.sleep(0.1)
    return ToolResult(ok=True, tool="slow_tool", data={"done": True})


def test_langgraph_runner_stops_on_tool_timeout() -> None:
    client = MagicMock()
    client.chat.completions.create.return_value = _response(
        _message(None, [_tool_call("slow_tool", "{}")])
    )
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="slow_tool",
                description="Sleep longer than the configured timeout.",
                args_model=SlowArgs,
                runner=_slow_tool,
            )
        ]
    )
    runner = LangGraphAgentRunner(
        _config(tool_timeout_seconds=0.01),
        client=client,
        registry=registry,
    )

    result = runner.run("Use a slow tool.")

    assert result.ok is False
    assert result.stop_reason == "tool_timeout"
