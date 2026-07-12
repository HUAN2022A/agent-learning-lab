"""Subprocess checks for documented runtime entry points."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_memory_demo_runs_from_project_root() -> None:
    result = subprocess.run(
        [sys.executable, "06_memory/demo.py"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert "Recent conversation:" in result.stdout


def test_langgraph_demo_import_check_runs_from_project_root() -> None:
    result = subprocess.run(
        [sys.executable, "07_langgraph/demo.py", "--check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert "import check passed" in result.stdout


def test_fastapi_server_import_check_runs_from_project_root() -> None:
    result = subprocess.run(
        [sys.executable, "08_fastapi_service/server.py", "--check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert "import check passed" in result.stdout


def test_knowledge_qa_app_import_check_runs_from_project_root() -> None:
    result = subprocess.run(
        [sys.executable, "knowledge_qa_app/server.py", "--check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert "import check passed" in result.stdout
