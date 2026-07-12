"""FastAPI application for the agent learning lab."""

import json
from collections.abc import AsyncIterator, Callable
from typing import Protocol

from api_models import ChatRequest, ChatResponse, HealthResponse, TraceEventResponse
from config import AgentConfig
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from graph_runner import LangGraphAgentRunner, LangGraphRunResult

from shared.client import build_client
from shared.exceptions import ConfigurationError


class AgentBackend(Protocol):
    """Minimal backend interface used by the API layer."""

    def run(self, user_input: str, *, thread_id: str = "default") -> LangGraphRunResult:
        """Run an agent turn."""


AgentFactory = Callable[[], AgentBackend]


def create_app(agent_factory: AgentFactory | None = None) -> FastAPI:
    """Create a configured FastAPI app."""
    app = FastAPI(title="Agent Learning Lab", version="0.1.0")
    app.state.agent_factory = agent_factory or _default_agent_factory

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        settings = AgentConfig()
        return HealthResponse(
            status="ok",
            service="agent-learning-lab",
            model=settings.llm_model,
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        backend = _build_backend(app.state.agent_factory)
        result = backend.run(request.message, thread_id=request.thread_id)
        return _response_from_result(result)

    @app.post("/chat/stream")
    async def chat_stream(request: ChatRequest) -> StreamingResponse:
        backend = _build_backend(app.state.agent_factory)
        result = backend.run(request.message, thread_id=request.thread_id)
        return StreamingResponse(_stream_result(result), media_type="application/x-ndjson")

    return app


def _default_agent_factory() -> LangGraphAgentRunner:
    config = AgentConfig()
    return LangGraphAgentRunner(config, client=build_client(config))


def _build_backend(factory: AgentFactory) -> AgentBackend:
    try:
        return factory()
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _response_from_result(result: LangGraphRunResult) -> ChatResponse:
    return ChatResponse(
        ok=result.ok,
        stop_reason=result.stop_reason,
        answer=result.final_answer,
        error=result.error,
        step_count=result.step_count,
        trace=[TraceEventResponse.model_validate(event) for event in result.trace],
    )


async def _stream_result(result: LangGraphRunResult) -> AsyncIterator[str]:
    yield json.dumps({"event": "start"}, ensure_ascii=False) + "\n"
    for event in result.trace:
        yield json.dumps({"event": "trace", "data": event}, ensure_ascii=False) + "\n"
    payload = _response_from_result(result).model_dump()
    yield json.dumps({"event": "final", "data": payload}, ensure_ascii=False) + "\n"


app = create_app()
