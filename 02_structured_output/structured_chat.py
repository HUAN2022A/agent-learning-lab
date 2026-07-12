"""Structured output strategies built on OpenAI-compatible Chat Completions."""

import json
from enum import StrEnum
from typing import Any, cast

from models import StructuredChatAnswer
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
)
from openai.types.chat import ChatCompletionMessageParam
from pydantic import ValidationError

from shared.client import build_client
from shared.config import Settings, get_settings
from shared.exceptions import LLMRequestError, StructuredOutputError

SYSTEM_PROMPT = "You return concise, useful answers for structured output demos."
JSON_INSTRUCTION = (
    "Return only a JSON object with these fields: answer, category, confidence, "
    "need_tool, reason. category must be one of knowledge, calculation, coding, other. "
    "confidence must be between 0 and 1. reason may be null unless need_tool is true."
)


class StructuredOutputStrategy(StrEnum):
    """Supported structured output request strategies."""

    PROMPT_JSON = "prompt_json"
    JSON_MODE = "json_mode"
    STRUCTURED_OUTPUTS = "structured_outputs"


class StructuredOutputResult:
    """Result of a structured request, including safe validation diagnostics."""

    def __init__(
        self,
        *,
        answer: StructuredChatAnswer | None,
        fallback_text: str | None,
        strategy: StructuredOutputStrategy,
        attempts: int,
        errors: list[str],
    ) -> None:
        """Create a result for either validated data or fallback text."""
        self.answer = answer
        self.fallback_text = fallback_text
        self.strategy = strategy
        self.attempts = attempts
        self.errors = errors

    @property
    def is_fallback(self) -> bool:
        """Return whether validation failed and text fallback was used."""
        return self.answer is None


def request_structured_answer(
    user_question: str,
    *,
    strategy: StructuredOutputStrategy = StructuredOutputStrategy.STRUCTURED_OUTPUTS,
    client: OpenAI | None = None,
    settings: Settings | None = None,
) -> StructuredOutputResult:
    """Request and validate a structured answer with bounded retries and fallback."""
    if not user_question.strip():
        raise ValueError("user_question must not be empty")

    resolved_settings = settings or get_settings()
    resolved_client = client or build_client(resolved_settings)
    max_retries = resolved_settings.structured_output_max_retries
    errors: list[str] = []

    for attempt_index in range(max_retries + 1):
        try:
            raw_content = _create_structured_completion(
                resolved_client,
                resolved_settings,
                user_question,
                strategy,
                errors,
            )
            answer = _parse_and_validate(raw_content)
            return StructuredOutputResult(
                answer=answer,
                fallback_text=None,
                strategy=strategy,
                attempts=attempt_index + 1,
                errors=errors,
            )
        except StructuredOutputError as exc:
            errors.append(str(exc))

    fallback_text = _request_text_fallback(resolved_client, resolved_settings, user_question)
    return StructuredOutputResult(
        answer=None,
        fallback_text=fallback_text,
        strategy=strategy,
        attempts=max_retries + 1,
        errors=errors,
    )


def _create_structured_completion(
    client: OpenAI,
    settings: Settings,
    user_question: str,
    strategy: StructuredOutputStrategy,
    prior_errors: list[str],
) -> str:
    messages = _build_messages(user_question, prior_errors)
    request_kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
    }
    if strategy is StructuredOutputStrategy.JSON_MODE:
        request_kwargs["response_format"] = {"type": "json_object"}
    elif strategy is StructuredOutputStrategy.STRUCTURED_OUTPUTS:
        request_kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_chat_answer",
                "strict": True,
                "schema": StructuredChatAnswer.model_json_schema(),
            },
        }

    try:
        response = client.chat.completions.create(**request_kwargs)
    except BadRequestError as exc:
        if strategy is StructuredOutputStrategy.STRUCTURED_OUTPUTS:
            return _create_structured_completion(
                client,
                settings,
                user_question,
                StructuredOutputStrategy.JSON_MODE,
                prior_errors,
            )
        raise _to_llm_request_error(exc) from exc
    except (APITimeoutError, AuthenticationError, APIConnectionError, APIError) as exc:
        raise _to_llm_request_error(exc) from exc
    except Exception as exc:
        raise LLMRequestError(
            "An unexpected error occurred while requesting structured output."
        ) from exc

    content = response.choices[0].message.content
    if content is None or not content.strip():
        raise StructuredOutputError("empty model response")
    return str(content)


def _request_text_fallback(client: OpenAI, settings: Settings, user_question: str) -> str:
    messages = cast(
        list[ChatCompletionMessageParam],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_question},
        ],
    )
    try:
        response = client.chat.completions.create(model=settings.llm_model, messages=messages)
    except (APITimeoutError, AuthenticationError, APIConnectionError, APIError) as exc:
        raise _to_llm_request_error(exc) from exc
    except Exception as exc:
        raise LLMRequestError(
            "An unexpected error occurred while requesting text fallback."
        ) from exc

    content = response.choices[0].message.content
    if content is None or not content.strip():
        raise LLMRequestError("The fallback response was empty.")
    return content.strip()


def _parse_and_validate(raw_content: str) -> StructuredChatAnswer:
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError("invalid json response") from exc

    try:
        return StructuredChatAnswer.model_validate(payload)
    except ValidationError as exc:
        raise StructuredOutputError(_summarize_validation_error(exc)) from exc


def _build_messages(
    user_question: str, prior_errors: list[str]
) -> list[ChatCompletionMessageParam]:
    repair_instruction = ""
    if prior_errors:
        repair_instruction = " Previous validation failed. Fix these issues: " + "; ".join(
            prior_errors[-3:]
        )
    return cast(
        list[ChatCompletionMessageParam],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{JSON_INSTRUCTION}{repair_instruction}\nQuestion: {user_question}",
            },
        ],
    )


def _summarize_validation_error(exc: ValidationError) -> str:
    summaries: list[str] = []
    for error in exc.errors(include_input=False):
        location = ".".join(str(part) for part in error["loc"]) or "model"
        summaries.append(f"{location}: {error['type']}")
    return "validation failed: " + "; ".join(summaries)


def _to_llm_request_error(exc: Exception) -> LLMRequestError:
    if isinstance(exc, APITimeoutError):
        return LLMRequestError("The LLM request timed out. Please try again.")
    if isinstance(exc, AuthenticationError):
        return LLMRequestError("LLM authentication failed. Check LLM_API_KEY.")
    if isinstance(exc, APIConnectionError):
        return LLMRequestError(
            "Could not connect to the LLM service. Check LLM_BASE_URL and your network."
        )
    return LLMRequestError("The LLM service returned an API error.")
