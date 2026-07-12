"""Tests for environment-backed settings."""

import pytest
from pydantic import ValidationError

from shared.config import get_settings


def test_settings_load_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("LLM_MAX_RETRIES", "4")
    monkeypatch.setenv("STRUCTURED_OUTPUT_MAX_RETRIES", "3")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = get_settings()

    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "test-key"
    assert settings.llm_base_url == "https://example.test/v1"
    assert settings.llm_model == "test-model"
    assert settings.llm_timeout_seconds == 45
    assert settings.llm_max_retries == 4
    assert settings.structured_output_max_retries == 3
    assert settings.log_level == "DEBUG"
    assert get_settings() is settings


@pytest.mark.parametrize("value", ["0", "-1", "301"])
def test_invalid_timeout_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", value)

    with pytest.raises(ValidationError):
        get_settings()


@pytest.mark.parametrize("value", ["-1", "11"])
def test_invalid_retry_count_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("LLM_MAX_RETRIES", value)

    with pytest.raises(ValidationError):
        get_settings()


@pytest.mark.parametrize("value", ["-1", "6"])
def test_invalid_structured_output_retry_count_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("STRUCTURED_OUTPUT_MAX_RETRIES", value)

    with pytest.raises(ValidationError):
        get_settings()
