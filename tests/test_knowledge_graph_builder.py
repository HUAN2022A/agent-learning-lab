"""Tests for lightweight GraphRAG graph extraction."""

from rag_models import DocumentChunk, SearchResult

from knowledge_qa_app.graph_builder import (
    build_knowledge_graph,
    expand_graph_context,
    merge_vector_and_graph_results,
)


def _chunk(chunk_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        source_id="guide.md",
        text=text,
        start_char=0,
        end_char=len(text),
    )


def test_build_knowledge_graph_extracts_entities_and_relations() -> None:
    graph = build_knowledge_graph([_chunk("guide.md#1", "Python uses FastAPI for Knowledge QA.")])

    labels = {entity.label for entity in graph.entities}

    assert "python" in labels
    assert "fastapi" in labels
    assert any(
        relation.source == "python" or relation.target == "python" for relation in graph.relations
    )


def test_expand_graph_context_returns_related_chunks() -> None:
    graph = build_knowledge_graph(
        [
            _chunk("guide.md#1", "Python uses FastAPI for Knowledge QA."),
            _chunk("guide.md#2", "FastAPI exposes local APIs."),
        ]
    )

    context = expand_graph_context("How does Python connect to FastAPI?", graph)

    assert context.entities
    assert "guide.md#1" in context.chunk_ids
    assert context.relations


def test_merge_vector_and_graph_results_adds_graph_chunks() -> None:
    vector_chunk = _chunk("guide.md#1", "Python vector hit.")
    graph_chunk = _chunk("guide.md#2", "FastAPI graph expansion.")
    graph = build_knowledge_graph([vector_chunk, graph_chunk])
    context = expand_graph_context("FastAPI", graph)

    merged = merge_vector_and_graph_results(
        [SearchResult(chunk=vector_chunk, score=0.8)],
        context,
        {vector_chunk.chunk_id: vector_chunk, graph_chunk.chunk_id: graph_chunk},
    )

    assert {result.chunk.chunk_id for result in merged} == {"guide.md#1", "guide.md#2"}
