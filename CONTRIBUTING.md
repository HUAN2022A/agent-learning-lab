# Contributing to agent-learning-lab

Thanks for your interest in contributing! This repository focuses on reproducible, production-oriented LLM Agent engineering exercises.

## Local Setup

```bash
uv python install 3.12
uv sync --dev --locked
```

## Quality Checks

Before opening a pull request, please ensure all checks pass locally:

```bash
uv run ruff check .
uv run mypy shared 01_llm_chat 02_structured_output 03_tool_calling 04_agent_loop 05_rag 06_memory 07_langgraph 08_fastapi_service tests
uv run pytest
```

## Guidelines

- Keep modules self-contained and testable offline using mocks where possible.
- Never commit real API keys, `.env` files, or private datasets (use `.env.example` for placeholders).
- Follow Conventional Commits (e.g. `feat:`, `fix:`, `docs:`, `ci:`, `test:`).
