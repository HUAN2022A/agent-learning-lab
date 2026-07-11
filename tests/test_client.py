"""Tests for client construction validation."""

import pytest

from shared.client import build_client
from shared.config import Settings
from shared.exceptions import ConfigurationError


def test_missing_api_key_has_clear_error() -> None:
    settings = Settings(llm_api_key=None)

    with pytest.raises(ConfigurationError, match="LLM_API_KEY is required"):
        build_client(settings)


def test_build_client_does_not_send_request() -> None:
    settings = Settings(llm_api_key="test-key", llm_base_url="https://example.test/v1")

    client = build_client(settings)

    assert client.api_key == "test-key"
