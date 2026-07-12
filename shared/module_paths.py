"""Runtime import path helpers for numbered learning modules."""

import sys
from pathlib import Path

MODULE_DIRS = (
    "01_llm_chat",
    "02_structured_output",
    "03_tool_calling",
    "04_agent_loop",
    "05_rag",
    "06_memory",
    "07_langgraph",
    "08_fastapi_service",
    "knowledge_qa_app",
)


def install_learning_module_paths(root: Path | None = None) -> None:
    """Make numbered learning modules importable in demos, tests, and services."""
    project_root = root or Path(__file__).resolve().parents[1]
    for module_dir in reversed(MODULE_DIRS):
        path = str(project_root / module_dir)
        if path not in sys.path:
            sys.path.insert(0, path)
