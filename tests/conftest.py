"""Shared test isolation for environment-backed settings."""

import sys
from collections.abc import Generator
from pathlib import Path

import pytest

from shared.config import get_settings

LLM_CHAT_DIR = Path(__file__).parents[1] / "01_llm_chat"
STRUCTURED_OUTPUT_DIR = Path(__file__).parents[1] / "02_structured_output"
TOOL_CALLING_DIR = Path(__file__).parents[1] / "03_tool_calling"
AGENT_LOOP_DIR = Path(__file__).parents[1] / "04_agent_loop"
RAG_DIR = Path(__file__).parents[1] / "05_rag"
MEMORY_DIR = Path(__file__).parents[1] / "06_memory"
LANGGRAPH_DIR = Path(__file__).parents[1] / "07_langgraph"
FASTAPI_DIR = Path(__file__).parents[1] / "08_fastapi_service"
sys.path.insert(0, str(LLM_CHAT_DIR))
sys.path.insert(0, str(STRUCTURED_OUTPUT_DIR))
sys.path.insert(0, str(TOOL_CALLING_DIR))
sys.path.insert(0, str(AGENT_LOOP_DIR))
sys.path.insert(0, str(RAG_DIR))
sys.path.insert(0, str(MEMORY_DIR))
sys.path.insert(0, str(LANGGRAPH_DIR))
sys.path.insert(0, str(FASTAPI_DIR))


@pytest.fixture(autouse=True)
def clear_settings_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Generator[None, None, None]:
    """Keep settings and local dotenv files isolated between tests."""
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
