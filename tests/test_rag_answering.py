"""Tests for grounded RAG answer helpers."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from answering import answer_with_citations, build_context, extractive_answer
from rag_models import DocumentChunk, SearchResult

from shared.config import Settings
from shared.exceptions import LLMRequestError


def _result(text: str, *, source_id: str = "doc.md", score: float = 0.75) -> SearchResult:
    return SearchResult(
        chunk=DocumentChunk(
            chunk_id=f"{source_id}#1",
            source_id=source_id,
            text=text,
            start_char=0,
            end_char=len(text),
        ),
        score=score,
    )


def test_build_context_numbers_sources() -> None:
    context = build_context([_result("RAG uses retrieved context.")])

    assert "[1] source=doc.md chunk=doc.md#1" in context
    assert "RAG uses retrieved context." in context


def test_extractive_answer_returns_citations() -> None:
    answer = extractive_answer("What is RAG?", [_result("RAG retrieves context.")])

    assert "RAG retrieves context." in answer.answer
    assert answer.citations[0].source_id == "doc.md"


def test_answer_with_citations_calls_model_with_context() -> None:
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Use retrieval. [1]"))]
    )

    answer = answer_with_citations(
        "How should I answer?",
        [_result("Use retrieval before answering.")],
        client=client,
        settings=Settings(llm_api_key="test"),
    )

    assert answer.answer == "Use retrieval. [1]"
    assert answer.citations[0].chunk_id == "doc.md#1"
    request = client.chat.completions.create.call_args.kwargs
    assert "Use retrieval before answering." in request["messages"][1]["content"]


def test_answer_with_citations_rejects_empty_model_response() -> None:
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=" "))]
    )

    with pytest.raises(LLMRequestError, match="empty"):
        answer_with_citations(
            "Question?",
            [_result("Context.")],
            client=client,
            settings=Settings(llm_api_key="test"),
        )
