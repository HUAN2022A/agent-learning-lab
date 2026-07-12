"""Tests for the FastAPI service layer."""

import json
from collections.abc import Iterator

from app import create_app
from fastapi.testclient import TestClient
from graph_runner import LangGraphRunResult

from shared.exceptions import ConfigurationError


class FakeBackend:
    """Deterministic fake agent backend for API tests."""

    run_called = False

    def run(self, user_input: str, *, thread_id: str = "default") -> LangGraphRunResult:
        """Return a canned agent result."""
        self.run_called = True
        return LangGraphRunResult(
            ok=True,
            stop_reason="final_answer",
            final_answer=f"{thread_id}: {user_input}",
            error=None,
            step_count=1,
            trace=[{"type": "llm_request", "message": "step=1"}],
        )

    def stream_events(
        self, user_input: str, *, thread_id: str = "default"
    ) -> Iterator[dict[str, object]]:
        """Yield canned stream events without calling run."""
        yield {"event": "start"}
        yield {"event": "trace", "data": {"type": "llm_request", "message": "step=1"}}
        yield {
            "event": "final",
            "data": {
                "ok": True,
                "stop_reason": "final_answer",
                "answer": f"{thread_id}: {user_input}",
                "error": None,
                "step_count": 1,
                "trace": [{"type": "llm_request", "message": "step=1"}],
            },
        }


def test_health_does_not_require_agent_configuration() -> None:
    client = TestClient(create_app(lambda: FakeBackend()))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_returns_agent_response() -> None:
    client = TestClient(create_app(lambda: FakeBackend()))

    response = client.post("/chat", json={"message": "hello", "thread_id": "abc"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["answer"] == "abc: hello"
    assert payload["trace"][0]["type"] == "llm_request"


def test_chat_rejects_blank_message() -> None:
    client = TestClient(create_app(lambda: FakeBackend()))

    response = client.post("/chat", json={"message": " "})

    assert response.status_code == 422


def test_chat_maps_configuration_error_to_503() -> None:
    def broken_factory() -> FakeBackend:
        raise ConfigurationError("missing key")

    client = TestClient(create_app(broken_factory))

    response = client.post("/chat", json={"message": "hello"})

    assert response.status_code == 503
    assert response.json()["detail"] == "missing key"


def test_stream_returns_ndjson_events() -> None:
    backend = FakeBackend()
    client = TestClient(create_app(lambda: backend))

    response = client.post("/chat/stream", json={"message": "hello"})

    assert response.status_code == 200
    lines = [json.loads(line) for line in response.text.strip().splitlines()]
    assert lines[0]["event"] == "start"
    assert lines[1]["event"] == "trace"
    assert lines[-1]["event"] == "final"
    assert lines[-1]["data"]["answer"] == "default: hello"
    assert backend.run_called is False
