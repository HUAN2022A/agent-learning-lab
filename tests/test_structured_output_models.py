import pytest
from models import StructuredChatAnswer
from pydantic import ValidationError


def test_structured_chat_answer_accepts_valid_payload() -> None:
    answer = StructuredChatAnswer.model_validate(
        {
            "answer": "Use a list comprehension.",
            "category": "coding",
            "confidence": 0.9,
            "need_tool": False,
            "reason": None,
        }
    )

    assert answer.answer == "Use a list comprehension."
    assert answer.category == "coding"


def test_missing_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        StructuredChatAnswer.model_validate(
            {
                "answer": "A fact.",
                "category": "knowledge",
                "confidence": 0.8,
                "need_tool": False,
            }
        )


def test_invalid_category_is_rejected() -> None:
    with pytest.raises(ValidationError):
        StructuredChatAnswer.model_validate(
            {
                "answer": "A fact.",
                "category": "science",
                "confidence": 0.8,
                "need_tool": False,
                "reason": None,
            }
        )


def test_confidence_out_of_range_is_rejected() -> None:
    with pytest.raises(ValidationError):
        StructuredChatAnswer.model_validate(
            {
                "answer": "A fact.",
                "category": "knowledge",
                "confidence": 1.4,
                "need_tool": False,
                "reason": None,
            }
        )


def test_extra_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        StructuredChatAnswer.model_validate(
            {
                "answer": "A fact.",
                "category": "knowledge",
                "confidence": 0.8,
                "need_tool": False,
                "reason": None,
                "source": "unexpected",
            }
        )


def test_need_tool_requires_reason() -> None:
    with pytest.raises(ValidationError):
        StructuredChatAnswer.model_validate(
            {
                "answer": "I need to calculate it.",
                "category": "calculation",
                "confidence": 0.5,
                "need_tool": True,
                "reason": " ",
            }
        )
