import time
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

from config import AgentConfig
from openai import OpenAI
from pydantic import BaseModel
from registry import ToolDefinition, ToolRegistry, build_default_registry
from runner import AgentRunner
from schemas import ToolResult


def _tool_call(name: str, arguments: str, call_id: str = "call_1") -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def _message(
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _response(message: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _config(**overrides: object) -> AgentConfig:
    values: dict[str, object] = {
        "llm_api_key": "test-key",
        "llm_model": "test-model",
        "max_steps": 6,
        "agent_timeout_seconds": 5.0,
        "tool_timeout_seconds": 1.0,
        "llm_timeout_seconds": 1.0,
        "max_consecutive_tool_failures": 2,
        "repeated_tool_call_limit": 3,
    }
    values.update(overrides)
    return AgentConfig.model_validate(values)


def test_agent_loop_direct_answer() -> None:
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.return_value = _response(_message(content="Done."))

    result = AgentRunner(_config(), client=cast(OpenAI, client)).run("Say hi")

    assert result.ok
    assert result.stop_reason == "final_answer"
    assert result.final_answer == "Done."
    assert result.step_count == 1


def test_agent_loop_single_tool_call_then_answer() -> None:
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.side_effect = [
        _response(_message(tool_calls=[_tool_call("calculator", '{"expression":"2+3"}')])),
        _response(_message(content="2 + 3 = 5.")),
    ]

    result = AgentRunner(_config(), client=cast(OpenAI, client)).run("Calculate 2+3")

    assert result.ok
    assert result.final_answer == "2 + 3 = 5."
    assert client.chat.completions.create.call_count == 2


def test_agent_loop_multi_step_tool_calls() -> None:
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.side_effect = [
        _response(_message(tool_calls=[_tool_call("calculator", '{"expression":"2+3"}', "a")])),
        _response(_message(tool_calls=[_tool_call("calculator", '{"expression":"5*4"}', "b")])),
        _response(_message(content="The final answer is 20.")),
    ]

    result = AgentRunner(_config(), client=cast(OpenAI, client)).run("Do two calculations")

    assert result.ok
    assert result.step_count == 3
    assert result.final_answer == "The final answer is 20."


def test_agent_loop_stops_at_max_steps() -> None:
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.side_effect = [
        _response(_message(tool_calls=[_tool_call("calculator", '{"expression":"1+1"}', "a")])),
        _response(_message(tool_calls=[_tool_call("calculator", '{"expression":"2+2"}', "b")])),
    ]

    result = AgentRunner(
        _config(max_steps=2, repeated_tool_call_limit=10), client=cast(OpenAI, client)
    ).run("Keep going")

    assert not result.ok
    assert result.stop_reason == "max_steps"
    assert result.step_count == 2


def test_agent_loop_stops_repeated_tool_call() -> None:
    client = MagicMock(spec=OpenAI)
    repeated = _tool_call("calculator", '{ "expression" : "1+1" }')
    same_normalized = _tool_call("calculator", '{"expression":"1+1"}')
    client.chat.completions.create.side_effect = [
        _response(_message(tool_calls=[repeated])),
        _response(_message(tool_calls=[same_normalized])),
    ]

    result = AgentRunner(_config(repeated_tool_call_limit=2), client=cast(OpenAI, client)).run(
        "Repeat"
    )

    assert not result.ok
    assert result.stop_reason == "repeated_tool_call"


def test_agent_loop_stops_consecutive_tool_failures() -> None:
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.return_value = _response(
        _message(tool_calls=[_tool_call("unknown", "{}")])
    )

    result = AgentRunner(_config(max_consecutive_tool_failures=1), client=cast(OpenAI, client)).run(
        "Use bad tool"
    )

    assert not result.ok
    assert result.stop_reason == "tool_failures"


def test_agent_loop_handles_model_request_exception() -> None:
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.side_effect = RuntimeError("boom")

    result = AgentRunner(_config(), client=cast(OpenAI, client)).run("Hello")

    assert not result.ok
    assert result.stop_reason == "model_error"
    assert result.error is not None


class SlowArgs(BaseModel):
    seconds: float


def _slow_tool(args: BaseModel) -> ToolResult:
    parsed = cast(SlowArgs, args)
    time.sleep(parsed.seconds)
    return ToolResult(ok=True, tool="slow_tool", data={"slept": parsed.seconds})


def test_agent_loop_stops_on_single_tool_timeout() -> None:
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.return_value = _response(
        _message(tool_calls=[_tool_call("slow_tool", '{"seconds":0.2}')])
    )
    registry = ToolRegistry(
        [
            ToolDefinition(
                name="slow_tool",
                description="Sleep for a while.",
                args_model=SlowArgs,
                runner=_slow_tool,
            )
        ]
    )

    result = AgentRunner(
        _config(tool_timeout_seconds=0.01, agent_timeout_seconds=2.0),
        client=cast(OpenAI, client),
        registry=registry,
    ).run("Sleep")

    assert not result.ok
    assert result.stop_reason == "tool_timeout"


def test_agent_loop_stops_on_total_timeout() -> None:
    client = MagicMock(spec=OpenAI)

    def slow_response(**_: object) -> SimpleNamespace:
        time.sleep(0.2)
        return _response(_message(content="late"))

    client.chat.completions.create.side_effect = slow_response

    result = AgentRunner(
        _config(agent_timeout_seconds=0.01, llm_timeout_seconds=2.0),
        client=cast(OpenAI, client),
    ).run("Timeout")

    assert not result.ok
    assert result.stop_reason == "agent_timeout"


def test_agent_loop_malformed_arguments_count_as_tool_failure() -> None:
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.return_value = _response(
        _message(tool_calls=[_tool_call("calculator", "not json")])
    )

    result = AgentRunner(
        _config(max_consecutive_tool_failures=1),
        client=cast(OpenAI, client),
        registry=build_default_registry(),
    ).run("Bad args")

    assert not result.ok
    assert result.stop_reason == "tool_failures"
    assert any("ok=False" in event.detail for event in result.trace.events)
