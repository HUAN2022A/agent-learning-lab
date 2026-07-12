"""FastAPI app for the personal knowledge QA assistant."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.module_paths import install_learning_module_paths

install_learning_module_paths()

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from knowledge_qa_app.index_store import KnowledgeIndexStore
from knowledge_qa_app.models import AskRequest, AskResponse, HealthResponse, IndexResponse
from knowledge_qa_app.qa_service import KnowledgeQAService
from shared.config import Settings, get_settings
from shared.exceptions import ConfigurationError, LLMRequestError

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the knowledge QA FastAPI app."""
    resolved_settings = settings or get_settings()
    app = FastAPI(title="Personal Knowledge QA", version="0.1.0")

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        index_store = KnowledgeIndexStore(resolved_settings)
        return HealthResponse(status="ok", index=index_store.status())

    @app.post("/api/index", response_model=IndexResponse)
    def rebuild_index() -> IndexResponse:
        index_store = KnowledgeIndexStore(resolved_settings)
        try:
            snapshot = index_store.rebuild()
        except ConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return IndexResponse(
            status="indexed",
            document_count=len(snapshot.documents),
            chunk_count=len(snapshot.chunks),
            used_backend=snapshot.embedding_backend,
        )

    @app.post("/api/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        service = KnowledgeQAService(resolved_settings)
        try:
            return service.ask(request.question, top_k=request.top_k)
        except ConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
