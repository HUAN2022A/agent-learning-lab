"""Factory for the OpenAI-compatible client."""

from openai import OpenAI

from shared.config import Settings, get_settings
from shared.exceptions import ConfigurationError


def build_client(settings: Settings | None = None) -> OpenAI:
    """Build a configured client without making a network request."""
    resolved_settings = settings or get_settings()
    api_key = (
        resolved_settings.llm_api_key.get_secret_value()
        if resolved_settings.llm_api_key is not None
        else ""
    )
    if not api_key.strip():
        raise ConfigurationError(
            "LLM_API_KEY is required to build the LLM client. "
            "Set it in the environment or a local .env file."
        )
    if not resolved_settings.llm_model.strip():
        raise ConfigurationError("LLM_MODEL must not be empty.")

    if resolved_settings.llm_base_url:
        return OpenAI(
            api_key=api_key,
            base_url=resolved_settings.llm_base_url,
            timeout=resolved_settings.llm_timeout_seconds,
            max_retries=resolved_settings.llm_max_retries,
        )
    return OpenAI(
        api_key=api_key,
        timeout=resolved_settings.llm_timeout_seconds,
        max_retries=resolved_settings.llm_max_retries,
    )
