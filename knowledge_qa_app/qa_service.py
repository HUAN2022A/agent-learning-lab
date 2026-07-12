"""Question answering service for the personal knowledge app."""

from typing import Protocol

from answering import answer_with_citations
from openai import OpenAI

from knowledge_qa_app.graph_builder import expand_graph_context, merge_vector_and_graph_results
from knowledge_qa_app.index_store import KnowledgeIndexStore
from knowledge_qa_app.models import AskResponse, retrieved_chunk_from_result
from shared.client import build_client
from shared.config import Settings

INSUFFICIENT_ANSWER = "不知道，文档中没有足够依据。"


class AnswerGenerator(Protocol):
    """Answer generation contract used by tests and API."""

    def answer(self, question: str, results: object) -> str:
        """Generate an answer."""


class KnowledgeQAService:
    """Coordinate retrieval and grounded answer generation."""

    def __init__(
        self,
        settings: Settings,
        *,
        index_store: KnowledgeIndexStore | None = None,
        client: OpenAI | None = None,
    ) -> None:
        """Create a QA service."""
        self._settings = settings
        self._index_store = index_store or KnowledgeIndexStore(settings)
        self._client = client

    def ask(self, question: str, *, top_k: int = 4) -> AskResponse:
        """Answer a question from local documents."""
        snapshot, results = self._index_store.search(question, top_k=top_k)
        graph_context = expand_graph_context(question, snapshot.graph)
        chunks_by_id = {item.chunk.chunk_id: item.chunk for item in snapshot.chunks}
        merged_results = merge_vector_and_graph_results(results, graph_context, chunks_by_id)
        retrieved_chunks = [retrieved_chunk_from_result(result) for result in merged_results]
        if not merged_results:
            return AskResponse(
                answer=INSUFFICIENT_ANSWER,
                citations=[],
                used_backend=snapshot.embedding_backend,
                retrieved_chunks=[],
                graph_entities=graph_context.entities,
                graph_relations=graph_context.relations,
            )

        client = self._client or build_client(self._settings)
        grounded = answer_with_citations(
            question,
            merged_results,
            client=client,
            settings=self._settings,
        )
        return AskResponse(
            answer=grounded.answer,
            citations=grounded.citations,
            used_backend=snapshot.embedding_backend,
            retrieved_chunks=retrieved_chunks,
            graph_entities=graph_context.entities,
            graph_relations=graph_context.relations,
        )
