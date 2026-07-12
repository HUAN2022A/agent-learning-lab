from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import httpx
import pytest
from chat import request_completion
from conversation import Conversation
from openai import APIConnectionError, APITimeoutError, AuthenticationError, OpenAI

from shared.config import Settings
from shared.exceptions import LLMRequestError


def test_request_completion_uses_mock_response() -> None:
    conversation = Conversation("System")
    conversation.add_user_message("Hello")
    mock_client = MagicMock(spec=OpenAI)
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Mocked answer"))]
    )
    settings = Settings(llm_api_key="test-key", llm_model="test-model")

    result = request_completion(
        conversation,
        client=cast(OpenAI, mock_client),
        settings=settings,
    )

    assert result == "Mocked answer"
    assert conversation.get_messages()[-1] == {
        "role": "assistant",
        "content": "Mocked answer",
    }
    mock_client.chat.completions.create.assert_called_once_with(
        model="test-model",
        messages=[
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Hello"},
        ],
    )


def _authentication_error() -> AuthenticationError:
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response = httpx.Response(401, request=request)
    return AuthenticationError("invalid key", response=response, body=None)


@pytest.mark.parametrize(
    ("api_error", "expected_message"),
    [
        (
            APITimeoutError(httpx.Request("POST", "https://example.test")),
            "timed out",
        ),
        (_authentication_error(), "authentication failed"),
        (
            APIConnectionError(request=httpx.Request("POST", "https://example.test")),
            "Could not connect",
        ),
        (RuntimeError("unexpected"), "unexpected error"),
    ],
)
def test_api_failures_are_converted(api_error: Exception, expected_message: str) -> None:
    conversation = Conversation("System")
    mock_client = MagicMock(spec=OpenAI)
    mock_client.chat.completions.create.side_effect = api_error
    settings = Settings(llm_api_key="test-key")

    with pytest.raises(LLMRequestError, match=expected_message):
        request_completion(
            conversation,
            client=cast(OpenAI, mock_client),
            settings=settings,
        )
