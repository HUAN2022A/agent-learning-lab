import json
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

from executor import execute_tool_call, run_tool_calling_turn
from openai import OpenAI
from registry import build_default_registry

from shared.config import Settings


def _tool_call(name: str, arguments: str, call_id: str = "call_1") -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _message(
    content: str | None = None, tool_calls: list[SimpleNamespace] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _response(message: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_execute_tool_call_reports_missing_parameter() -> None:
    result = execute_tool_call(_tool_call("calculator", "{}"), build_default_registry())

    assert not result.ok
    assert result.tool == "calculator"
    assert result.error is not None
    assert "invalid tool arguments" in result.error
    assert "expression" in result.error


def test_execute_tool_call_reports_unknown_tool() -> None:
    result = execute_tool_call(_tool_call("unknown_tool", "{}"), build_default_registry())

    assert not result.ok
    assert result.tool == "unknown_tool"
    assert result.error == "unknown tool"


def test_model_without_tool_call_returns_direct_answer() -> None:
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.return_value = _response(_message(content="Direct answer."))
    settings = Settings(llm_api_key="test-key", llm_model="test-model")

    answer = run_tool_calling_turn("Hello", client=cast(OpenAI, client), settings=settings)

    assert answer == "Direct answer."
    assert client.chat.completions.create.call_count == 1


def test_model_multiple_tool_calls_are_executed_and_returned() -> None:
    client = MagicMock(spec=OpenAI)
    tool_calls = [
        _tool_call("calculator", '{"expression":"2+2"}', "call_calc"),
        _tool_call("get_current_datetime", '{"timezone":"UTC"}', "call_time"),
    ]
    client.chat.completions.create.side_effect = [
        _response(_message(tool_calls=tool_calls)),
        _response(_message(content="The result is 4 and the current UTC time was checked.")),
    ]
    settings = Settings(llm_api_key="test-key", llm_model="test-model")

    answer = run_tool_calling_turn(
        "Calculate and tell time", client=cast(OpenAI, client), settings=settings
    )

    assert answer == "The result is 4 and the current UTC time was checked."
    assert client.chat.completions.create.call_count == 2
    second_messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
    tool_messages = [message for message in second_messages if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == ["call_calc", "call_time"]
    assert all(json.loads(message["content"])["ok"] is True for message in tool_messages)
