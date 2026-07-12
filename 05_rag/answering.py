"""Grounded answer generation for local RAG."""

from typing import Protocol, cast

from openai import APIConnectionError, APIError, APITimeoutError, AuthenticationError, OpenAI
from openai.types.chat import ChatCompletionMessageParam
from rag_models import Citation, GroundedAnswer, SearchResult

from shared.config import Settings, get_settings
from shared.exceptions import LLMRequestError

SYSTEM_PROMPT = (
    "You answer only from the provided context. "
    "Cite sources with bracketed citation ids like [1]. "
    "If the context is insufficient, say you do not know from the provided documents."
)


class ModelMessage(Protocol):
    """Minimal assistant message returned by Chat Completions."""

    content: str | None


def build_context(results: list[SearchResult], *, max_chars: int = 4_000) -> str:
    """Build a compact numbered context block from search results."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    parts: list[str] = []
    used_chars = 0
    for index, result in enumerate(results, start=1):
        header = f"[{index}] source={result.chunk.source_id} chunk={result.chunk.chunk_id}\n"
        body = result.chunk.text.strip()
        block = header + body
        if used_chars + len(block) > max_chars:
            remaining = max_chars - used_chars - len(header)
            if remaining <= 0:
                break
            block = header + body[:remaining].rstrip()
        parts.append(block)
        used_chars += len(block)
        if used_chars >= max_chars:
            break
    return "\n\n".join(parts)


def answer_with_citations(
    question: str,
    results: list[SearchResult],
    *,
    client: OpenAI,
    settings: Settings | None = None,
) -> GroundedAnswer:
    """Ask the model to answer from retrieved chunks and return citations."""
    if not question.strip():
        raise ValueError("question must not be empty")
    if not results:
        return GroundedAnswer(
            answer="I do not know from the provided documents.",
            citations=[],
        )

    resolved_settings = settings or get_settings()
    context = build_context(results)
    messages = cast(
        list[ChatCompletionMessageParam],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nContext:\n{context}",
            },
        ],
    )
    message = _create_chat_completion(client, resolved_settings, messages)
    answer = message.content.strip() if message.content else ""
    if not answer:
        raise LLMRequestError("The LLM returned an empty grounded answer.")
    return GroundedAnswer(answer=answer, citations=_citations_from_results(results))


def extractive_answer(question: str, results: list[SearchResult]) -> GroundedAnswer:
    """Return a deterministic answer snippet without calling a model."""
    if not question.strip():
        raise ValueError("question must not be empty")
    if not results:
        return GroundedAnswer(
            answer="I do not know from the provided documents.",
            citations=[],
        )
    snippets = []
    for index, result in enumerate(results, start=1):
        snippets.append(f"[{index}] {result.chunk.text.strip()}")
    return GroundedAnswer(
        answer="\n\n".join(snippets),
        citations=_citations_from_results(results),
    )


def _citations_from_results(results: list[SearchResult]) -> list[Citation]:
    return [
        Citation(
            source_id=result.chunk.source_id,
            chunk_id=result.chunk.chunk_id,
            score=result.score,
        )
        for result in results
    ]


def _create_chat_completion(
    client: OpenAI,
    settings: Settings,
    messages: list[ChatCompletionMessageParam],
) -> ModelMessage:
    try:
        response = client.chat.completions.create(model=settings.llm_model, messages=messages)
    except APITimeoutError as exc:
        raise LLMRequestError("The LLM request timed out. Please try again.") from exc
    except AuthenticationError as exc:
        raise LLMRequestError("LLM authentication failed. Check LLM_API_KEY.") from exc
    except APIConnectionError as exc:
        raise LLMRequestError(
            "Could not connect to the LLM service. Check LLM_BASE_URL and your network."
        ) from exc
    except APIError as exc:
        raise LLMRequestError("The LLM service returned an API error.") from exc
    except Exception as exc:
        raise LLMRequestError("An unexpected error occurred during grounded answering.") from exc
    return cast(ModelMessage, response.choices[0].message)
