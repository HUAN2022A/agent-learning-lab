"""Chat Completion API integration for the basic chat module."""

from typing import cast

from conversation import Conversation
from openai import APIConnectionError, APIError, APITimeoutError, AuthenticationError, OpenAI
from openai.types.chat import ChatCompletionMessageParam

from shared.client import build_client
from shared.config import Settings, get_settings
from shared.exceptions import LLMRequestError


def request_completion(
    conversation: Conversation,
    *,
    client: OpenAI | None = None,
    settings: Settings | None = None,
) -> str:
    """Request one assistant response and append it to the conversation."""
    resolved_settings = settings or get_settings()
    resolved_client = client or build_client(resolved_settings)
    messages = cast(list[ChatCompletionMessageParam], conversation.get_messages())

    try:
        response = resolved_client.chat.completions.create(
            model=resolved_settings.llm_model,
            messages=messages,
        )
        content = response.choices[0].message.content
        if content is None or not content.strip():
            raise LLMRequestError("The model returned an empty text response.")
    except APITimeoutError as exc:
        raise LLMRequestError("The LLM request timed out. Please try again.") from exc
    except AuthenticationError as exc:
        raise LLMRequestError("LLM authentication failed. Check LLM_API_KEY.") from exc
    except APIConnectionError as exc:
        raise LLMRequestError(
            "Could not connect to the LLM service. Check LLM_BASE_URL and your network."
        ) from exc
    except APIError as exc:
        raise LLMRequestError(f"The LLM service returned an API error: {exc}") from exc
    except LLMRequestError:
        raise
    except Exception as exc:
        raise LLMRequestError("An unexpected error occurred while requesting the LLM.") from exc

    assistant_message = content.strip()
    conversation.add_assistant_message(assistant_message)
    return assistant_message
