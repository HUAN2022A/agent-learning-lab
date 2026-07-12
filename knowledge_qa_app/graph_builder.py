"""Lightweight knowledge graph extraction for GraphRAG."""

import itertools
import re
from collections import defaultdict

from embeddings import tokenize
from rag_models import DocumentChunk, SearchResult

from knowledge_qa_app.models import GraphContext, GraphEntity, GraphRelation, KnowledgeGraph

STOPWORDS = {
    "and",
    "are",
    "for",
    "from",
    "that",
    "the",
    "this",
    "with",
    "you",
    "your",
    "一个",
    "以及",
    "使用",
    "可以",
    "当前",
    "文档",
    "模块",
}

ENTITY_PATTERN = re.compile(
    r"[A-Z][A-Za-z0-9_]*(?:\s+[A-Z][A-Za-z0-9_]*)*|[\u4e00-\u9fff]{2,12}",
    re.UNICODE,
)


def build_knowledge_graph(chunks: list[DocumentChunk]) -> KnowledgeGraph:
    """Extract a co-occurrence knowledge graph from chunks."""
    entity_chunks: dict[str, set[str]] = defaultdict(set)
    entity_sources: dict[str, set[str]] = defaultdict(set)
    entity_mentions: dict[str, int] = defaultdict(int)
    relation_chunks: dict[tuple[str, str], set[str]] = defaultdict(set)
    relation_weights: dict[tuple[str, str], int] = defaultdict(int)

    for chunk in chunks:
        entities = extract_entities(chunk.text)
        for entity in entities:
            entity_chunks[entity].add(chunk.chunk_id)
            entity_sources[entity].add(chunk.source_id)
            entity_mentions[entity] += 1
        for left, right in itertools.combinations(entities, 2):
            ordered = sorted((left, right))
            key = (ordered[0], ordered[1])
            relation_chunks[key].add(chunk.chunk_id)
            relation_weights[key] += 1

    graph_entities = [
        GraphEntity(
            entity_id=entity,
            label=entity,
            mentions=entity_mentions[entity],
            chunk_ids=sorted(entity_chunks[entity]),
            source_ids=sorted(entity_sources[entity]),
        )
        for entity in sorted(entity_chunks)
    ]
    graph_relations = [
        GraphRelation(
            source=left,
            target=right,
            weight=relation_weights[(left, right)],
            chunk_ids=sorted(chunks_for_relation),
        )
        for (left, right), chunks_for_relation in sorted(relation_chunks.items())
    ]
    graph_relations.sort(key=lambda relation: relation.weight, reverse=True)
    return KnowledgeGraph(entities=graph_entities, relations=graph_relations)


def extract_entities(text: str, *, limit: int = 16) -> list[str]:
    """Extract normalized entity-like terms from text."""
    candidates: list[str] = []
    candidates.extend(match.group(0).strip().lower() for match in ENTITY_PATTERN.finditer(text))
    candidates.extend(token for token in tokenize(text) if len(token) >= 3)

    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = re.sub(r"\s+", " ", candidate).strip(" _-.,:;!?()[]{}").lower()
        if not normalized or normalized in STOPWORDS:
            continue
        if len(normalized) < 2 or normalized.isdigit():
            continue
        if normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
        if len(unique) >= limit:
            break
    return unique


def expand_graph_context(
    question: str,
    graph: KnowledgeGraph,
    *,
    max_entities: int = 8,
    max_relations: int = 12,
    max_chunks: int = 6,
) -> GraphContext:
    """Find related graph nodes, relations, and chunk ids for a question."""
    query_entities = set(extract_entities(question, limit=max_entities))
    if not query_entities:
        return GraphContext()

    entities_by_id = {entity.entity_id: entity for entity in graph.entities}
    matched_ids = {
        entity_id
        for entity_id in entities_by_id
        if entity_id in query_entities or any(query in entity_id for query in query_entities)
    }
    if not matched_ids:
        return GraphContext()

    related_relations = [
        relation
        for relation in graph.relations
        if relation.source in matched_ids or relation.target in matched_ids
    ][:max_relations]
    related_ids = set(matched_ids)
    for relation in related_relations:
        related_ids.add(relation.source)
        related_ids.add(relation.target)

    sorted_related_ids = sorted(
        related_ids,
        key=lambda item: entities_by_id[item].mentions,
        reverse=True,
    )
    related_entities = [
        entities_by_id[entity_id] for entity_id in sorted_related_ids if entity_id in entities_by_id
    ][:max_entities]

    chunk_ids: list[str] = []
    seen_chunks: set[str] = set()
    for entity in related_entities:
        for chunk_id in entity.chunk_ids:
            if chunk_id not in seen_chunks:
                seen_chunks.add(chunk_id)
                chunk_ids.append(chunk_id)
            if len(chunk_ids) >= max_chunks:
                break
        if len(chunk_ids) >= max_chunks:
            break

    return GraphContext(
        entities=related_entities,
        relations=related_relations,
        chunk_ids=chunk_ids,
    )


def merge_vector_and_graph_results(
    vector_results: list[SearchResult],
    graph_context: GraphContext,
    chunks_by_id: dict[str, DocumentChunk],
) -> list[SearchResult]:
    """Merge vector search results with graph-expanded chunks."""
    merged: dict[str, SearchResult] = {result.chunk.chunk_id: result for result in vector_results}
    for chunk_id in graph_context.chunk_ids:
        if chunk_id not in merged and chunk_id in chunks_by_id:
            merged[chunk_id] = SearchResult(chunk=chunks_by_id[chunk_id], score=0.05)
    return sorted(merged.values(), key=lambda result: result.score, reverse=True)
