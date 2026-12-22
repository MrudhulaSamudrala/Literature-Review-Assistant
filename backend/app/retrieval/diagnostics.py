"""Structured diagnostic logging for RAG retrieval and generation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from app.rag.graph_rag.models import GraphEntity, GraphRelationship
    from app.rag.vector_rag.models import RetrievedChunk
    from app.retrieval.query_understanding import QueryAnalysisResult

logger = logging.getLogger(__name__)


def log_rag_diagnostics(
    *,
    question: str,
    pipeline_mode: str,
    query_analysis: Optional[Any] = None,
    vector_candidates: Optional[list[Any]] = None,
    bm25_candidates: Optional[list[Any]] = None,
    graph_entities: Optional[list[Any]] = None,
    graph_relationships: Optional[list[Any]] = None,
    graph_candidates: Optional[list[Any]] = None,
    rrf_candidates: Optional[list[Any]] = None,
    reranked_chunks: Optional[list[Any]] = None,
    final_context: Optional[str] = None,
    raw_answer: Optional[str] = None,
    final_answer: Optional[str] = None,
    debug_enabled: bool = False,
) -> None:
    """Print structured, comprehensive retrieval diagnostics for inspection and debugging."""
    lines: list[str] = [
        "",
        f"=================== RAG DIAGNOSTICS ({pipeline_mode.upper()}) ===================",
        f"QUESTION: {question}",
    ]

    if query_analysis:
        lines.append(f"QUERY INTENT: {getattr(query_analysis.primary_intent, 'value', query_analysis.primary_intent)}")
        lines.append(f"REWRITTEN QUERY: {query_analysis.retrieval_query}")
        if getattr(query_analysis, "extracted_entities", None):
            lines.append(f"EXTRACTED ENTITIES: {', '.join(query_analysis.extracted_entities)}")
        if getattr(query_analysis, "preferred_sections", None):
            lines.append(f"PREFERRED SECTIONS: {', '.join(query_analysis.preferred_sections)}")

    if vector_candidates is not None:
        lines.append(f"\n--- VECTOR RETRIEVAL ({len(vector_candidates)} chunks) ---")
        for c in vector_candidates[:5]:
            snippet = c.text.strip().replace("\n", " ")[:120]
            lines.append(f"  [Rank {c.rank}] ID={c.chunk_id} Score={c.score} Page={c.page} Sec={c.section or 'N/A'}: {snippet}...")

    if bm25_candidates is not None:
        lines.append(f"\n--- BM25 RETRIEVAL ({len(bm25_candidates)} chunks) ---")
        for c in bm25_candidates[:5]:
            snippet = c.text.strip().replace("\n", " ")[:120]
            lines.append(f"  [Rank {c.rank}] ID={c.chunk_id} Score={c.score} Page={c.page} Sec={c.section or 'N/A'}: {snippet}...")

    if graph_relationships is not None or graph_entities is not None:
        n_ents = len(graph_entities) if graph_entities else 0
        n_rels = len(graph_relationships) if graph_relationships else 0
        lines.append(f"\n--- GRAPH RETRIEVAL ({n_ents} entities, {n_rels} relationships) ---")
        if graph_relationships:
            for r in graph_relationships[:5]:
                lines.append(f"  ({r.source}) -[{r.relation}]-> ({r.target})")

    if rrf_candidates is not None:
        lines.append(f"\n--- RRF FUSION ({len(rrf_candidates)} candidates) ---")
        for c in rrf_candidates[:5]:
            lines.append(f"  [Rank {c.rank}] ID={c.chunk_id} RRF_Score={c.score}")

    if reranked_chunks is not None:
        lines.append(f"\n--- RERANKER RESULTS ({len(reranked_chunks)} chunks selected) ---")
        for c in reranked_chunks:
            snippet = c.text.strip().replace("\n", " ")[:120]
            lines.append(f"  [Rank {c.rank}] ID={c.chunk_id} RerankScore={c.score} Sec={c.section}: {snippet}...")

    if final_context is not None:
        lines.append("\n--- FINAL CONTEXT SENT TO GENERATOR ---")
        lines.append(final_context[:800] + ("..." if len(final_context) > 800 else ""))

    if raw_answer is not None:
        lines.append(f"\nRAW MODEL OUTPUT:\n{raw_answer}")

    if final_answer is not None:
        lines.append(f"\nFINAL GENERATED ANSWER:\n{final_answer}")

    lines.append("====================================================================\n")

    log_str = "\n".join(lines)
    if debug_enabled:
        logger.info("%s", log_str)
    else:
        logger.debug("%s", log_str)
