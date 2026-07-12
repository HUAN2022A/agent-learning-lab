from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import httpx
import pytest
from openai import BadRequestError, OpenAI
from structured_chat import (
    StructuredOutputStrategy,
    _parse_and_validate,
    request_structured_answer,
)

from shared.config import Settings
from shared.exceptions import StructuredOutputError


def _response(content: str) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _mock_client(*contents: str) -> MagicMock:
    mock_client = MagicMock(spec=OpenAI)
    mock_client.chat.completions.create.side_effect = [_response(content) for content in contents]
    return mock_client


def test_prompt_json_structured_response_success() -> None:
    client = _mock_client(
        '{"answer":"It is a cache.","category":"knowledge","confidence":0.8,'
        '"need_tool":false,"reason":null}'
    )
    settings = Settings(llm_api_key="test-key", structured_output_max_retries=0)

    result = request_structured_answer(
        "What is an LRU cache?",
        strategy=StructuredOutputStrategy.PROMPT_JSON,
        client=cast(OpenAI, client),
        settings=settings,
    )

    assert result.answer is not None
    assert result.answer.category == "knowledge"
    assert not result.is_fallback
    assert result.attempts == 1


def test_json_mode_adds_response_format() -> None:
    client = _mock_client(
        '{"answer":"Use Python.","category":"coding","confidence":0.7,'
        '"need_tool":false,"reason":null}'
    )
    settings = Settings(llm_api_key="test-key", structured_output_max_retries=0)

    request_structured_answer(
        "How should I script it?",
        strategy=StructuredOutputStrategy.JSON_MODE,
        client=cast(OpenAI, client),
        settings=settings,
    )

    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["response_format"] == {"type": "json_object"}


def test_structured_outputs_adds_json_schema_response_format() -> None:
    client = _mock_client(
        '{"answer":"Use tests.","category":"coding","confidence":0.9,'
        '"need_tool":false,"reason":null}'
    )
    settings = Settings(llm_api_key="test-key", structured_output_max_retries=0)

    request_structured_answer(
        "How do I make this reliable?",
        client=cast(OpenAI, client),
        settings=settings,
    )

    response_format = client.chat.completions.create.call_args.kwargs["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True


def test_invalid_json_is_reported_safely() -> None:
    with pytest.raises(StructuredOutputError, match="invalid json response"):
        _parse_and_validate("not json")


@pytest.mark.parametrize(
    "content",
    [
        '{"answer":"A","category":"knowledge","confidence":0.8,"need_tool":false}',
        '{"answer":"A","category":"bad","confidence":0.8,"need_tool":false,"reason":null}',
        '{"answer":"A","category":"knowledge","confidence":2,"need_tool":false,"reason":null}',
        '{"answer":"A","category":"knowledge","confidence":0.8,"need_tool":false,'
        '"reason":null,"extra":true}',
    ],
)
def test_validation_failures_are_structured_errors(content: str) -> None:
    with pytest.raises(StructuredOutputError, match="validation failed"):
        _parse_and_validate(content)


def test_retry_then_success() -> None:
    client = _mock_client(
        "not json",
        '{"answer":"Retry worked.","category":"other","confidence":0.6,'
        '"need_tool":false,"reason":null}',
    )
    settings = Settings(llm_api_key="test-key", structured_output_max_retries=1)

    result = request_structured_answer(
        "Try again",
        client=cast(OpenAI, client),
        settings=settings,
    )

    assert result.answer is not None
    assert result.answer.answer == "Retry worked."
    assert result.errors == ["invalid json response"]
    assert result.attempts == 2


def test_fallback_after_max_retries() -> None:
    client = _mock_client("not json", "still not json", "plain fallback answer")
    settings = Settings(llm_api_key="test-key", structured_output_max_retries=1)

    result = request_structured_answer(
        "Fallback please",
        client=cast(OpenAI, client),
        settings=settings,
    )

    assert result.answer is None
    assert result.fallback_text == "plain fallback answer"
    assert result.is_fallback
    assert result.attempts == 2
    assert len(result.errors) == 2


def test_structured_outputs_bad_request_falls_back_to_json_mode() -> None:
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response = httpx.Response(400, request=request)
    bad_request = BadRequestError("unsupported response_format", response=response, body=None)
    client = MagicMock(spec=OpenAI)
    client.chat.completions.create.side_effect = [
        bad_request,
        _response(
            '{"answer":"JSON mode worked.","category":"other","confidence":0.5,'
            '"need_tool":false,"reason":null}'
        ),
    ]
    settings = Settings(llm_api_key="test-key", structured_output_max_retries=0)

    result = request_structured_answer(
        "Compatibility?",
        client=cast(OpenAI, client),
        settings=settings,
    )

    assert result.answer is not None
    assert result.answer.answer == "JSON mode worked."
    first_call = cast(dict[str, Any], client.chat.completions.create.call_args_list[0].kwargs)
    second_call = cast(dict[str, Any], client.chat.completions.create.call_args_list[1].kwargs)
    assert first_call["response_format"]["type"] == "json_schema"
    assert second_call["response_format"] == {"type": "json_object"}
