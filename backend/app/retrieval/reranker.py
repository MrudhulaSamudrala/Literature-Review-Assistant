"""Local candidate reranking and section-aware scoring module.

Reranks candidate chunks from dense, lexical, and graph retrieval using
local MiniLM semantic similarity, section affinity adjustments, entity matching,
and noise filtration.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import re
from typing import TYPE_CHECKING, Optional

import numpy as np

from app.config import Settings
if TYPE_CHECKING:
    from llama_index.core.base.embeddings.base import BaseEmbedding
    from app.rag.vector_rag.models import RetrievedChunk
from app.retrieval.query_understanding import QueryAnalysisResult, QueryIntent
from app.retrieval.section_utils import (
    infer_section_from_text,
    is_contributor_or_author_noise,
    is_pure_references,
)

logger = logging.getLogger(__name__)


@dataclass
class RerankedCandidate:
    chunk: RetrievedChunk
    semantic_score: float
    section_adjustment: float
    entity_adjustment: float
    final_score: float
    inferred_section: Optional[str]


class LocalReranker:
    """Local, zero-cost semantic reranker using SentenceTransformers and section awareness."""

    def __init__(self, settings: Settings, embed_model=None) -> None:
        self.settings = settings
        self._embed_model = embed_model

    def _get_embedding_model(self):
        if self._embed_model is None:
            try:
                from app.rag.vector_rag.indexer import _build_local_embedding
                model_name = getattr(self.settings, "reranker_model", "sentence-transformers/all-MiniLM-L6-v2")
                self._embed_model = _build_local_embedding(model_name)
            except Exception as exc:
                logger.warning("Could not initialize local reranker model: %s", exc)
                return None
        return self._embed_model

    def rerank(
        self,
        candidates: list[RetrievedChunk],
        query_analysis: QueryAnalysisResult,
        top_k: int = 3,
    ) -> list[RetrievedChunk]:
        """Rerank candidates using semantic similarity, section boosting, and noise filtering."""
        if not candidates:
            return []

        # 1. Deduplicate by chunk_id and text content
        unique_candidates: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        seen_hashes: set[int] = set()

        for c in candidates:
            if c.chunk_id in seen_ids:
                continue
            text_hash = hash(re.sub(r"\s+", " ", c.text.strip().lower()[:200]))
            if text_hash in seen_hashes:
                continue
            seen_ids.add(c.chunk_id)
            seen_hashes.add(text_hash)
            unique_candidates.append(c)

        if not unique_candidates:
            return []

        # If only 1 candidate, normalize section and return immediately
        if len(unique_candidates) == 1:
            c = unique_candidates[0]
            sec = infer_section_from_text(c.text, default=c.section)
            return [c.model_copy(update={"section": sec or c.section})]

        # 2. Get local embedding model
        embed_model = self._get_embedding_model()
        if embed_model is None:
            return unique_candidates[:top_k]
        query_text = query_analysis.retrieval_query
        try:
            query_vec = np.array(embed_model.get_query_embedding(query_text), dtype=np.float32)
            query_norm = np.linalg.norm(query_vec)
            if query_norm > 0:
                query_vec = query_vec / query_norm
        except Exception as exc:
            logger.warning("Failed to compute query vector for reranking: %s", exc)
            return unique_candidates[:top_k]

        scored: list[RerankedCandidate] = []
        for chunk in unique_candidates:
            # Check noise
            text = chunk.text
            is_contrib_noise = is_contributor_or_author_noise(text)
            is_ref_noise = is_pure_references(text)

            # Detect section
            sec = infer_section_from_text(text, default=chunk.section)
            sec_lower = sec.lower() if sec else ""

            # If user query is technical and this chunk is pure contributor / author dump, skip or heavily demote
            if is_contrib_noise:
                if query_analysis.primary_intent != QueryIntent.GENERAL:
                    logger.debug("Filtering out contributor noise chunk: %s", chunk.chunk_id)
                    continue

            if is_ref_noise and query_analysis.primary_intent != QueryIntent.GENERAL:
                logger.debug("Filtering out bibliography reference chunk: %s", chunk.chunk_id)
                continue

            try:
                # Truncate to first 600 chars for semantic scoring to focus on core topic
                chunk_embed_text = text[:800]
                chunk_vec = np.array(embed_model.get_text_embedding(chunk_embed_text), dtype=np.float32)
                chunk_norm = np.linalg.norm(chunk_vec)
                if chunk_norm > 0:
                    chunk_vec = chunk_vec / chunk_norm
                sim = float(np.dot(query_vec, chunk_vec))
            except Exception as exc:
                logger.warning("Error calculating embedding similarity for %s: %s", chunk.chunk_id, exc)
                sim = float(chunk.score or 0.0)

            # Section boost / penalty
            sec_adj = 0.0
            if sec_lower:
                for rank_idx, pref in enumerate(query_analysis.preferred_sections):
                    if pref in sec_lower:
                        # Higher priority section gets higher boost
                        sec_adj += max(0.18 - (rank_idx * 0.04), 0.06)
                        break
                for pen in query_analysis.penalized_sections:
                    if pen in sec_lower:
                        sec_adj -= 0.35
                        break

            # Entity match boost
            ent_adj = 0.0
            text_lower = text.lower()
            for ent in query_analysis.extracted_entities:
                if ent.lower() in text_lower:
                    ent_adj += 0.08

            # Specific intent signals in chunk text
            intent_boost = 0.0
            if query_analysis.primary_intent == QueryIntent.CONTRIBUTION:
                if re.search(r"\b(?:we\s+(?:introduce|present|propose)|main\s+contributions?|key\s+contributions?)\b", text_lower):
                    intent_boost += 0.20
            elif query_analysis.primary_intent == QueryIntent.METHODOLOGY:
                if re.search(r"\b(?:our\s+approach|recipe|method|procedure|pipeline|architecture)\b", text_lower):
                    intent_boost += 0.12
            elif query_analysis.primary_intent == QueryIntent.DATASET:
                if re.search(r"\b(?:dataset|benchmark|evaluated\s+on|corpus|training\s+set)\b", text_lower):
                    intent_boost += 0.15
            elif query_analysis.primary_intent == QueryIntent.LIMITATIONS:
                if re.search(r"\b(?:limitation|future\s+work|drawback|weakness|failure)\b", text_lower):
                    intent_boost += 0.20

            final_score = sim + sec_adj + ent_adj + intent_boost

            # Store updated chunk with normalized section
            updated_chunk = chunk.model_copy(
                update={
                    "section": sec or chunk.section,
                }
            )

            scored.append(
                RerankedCandidate(
                    chunk=updated_chunk,
                    semantic_score=round(sim, 4),
                    section_adjustment=round(sec_adj + intent_boost, 4),
                    entity_adjustment=round(ent_adj, 4),
                    final_score=round(final_score, 4),
                    inferred_section=sec,
                )
            )

        if not scored:
            # Fallback to initial candidates if all filtered
            return unique_candidates[:top_k]

        # Sort descending by final score
        scored.sort(key=lambda x: x.final_score, reverse=True)

        results: list[RetrievedChunk] = []
        for rank, item in enumerate(scored[:top_k], start=1):
            res_chunk = item.chunk.model_copy(
                update={
                    "rank": rank,
                    "score": item.final_score,
                }
            )
            results.append(res_chunk)

        return results
