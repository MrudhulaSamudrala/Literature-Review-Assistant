"""Run regression queries against the improved RAG pipeline."""

import os
import sys
import time

# Ensure backend in pythonpath
sys.path.insert(0, os.path.abspath("backend"))

from app.config import get_settings
from app.rag.hybrid_rag.service import HybridRAGService
from app.rag.vector_rag.service import VectorRAGService
from app.retrieval.query_understanding import analyze_query

def run_tests():
    settings = get_settings()
    settings.rag_debug = True

    print("=" * 80)
    print("RUNNING RAG REGRESSION TESTS")
    print(f"Embedding Provider: {settings.embedding_provider} ({settings.embedding_model})")
    print(f"LLM Provider: {settings.llm_provider} ({settings.llm_model})")
    print("=" * 80)

    v_service = VectorRAGService(settings)
    h_service = HybridRAGService(settings)

    paper_id = "P028"  # Ministral 3 paper

    test_queries = [
        "What are the main contributions of this paper?",
        "What is the proposed architecture?",
        "What are the key experimental results?",
        "What dataset was used?",
        "What are the main limitations?",
        "How does this work differ from previous approaches?",
    ]

    for q in test_queries:
        print("\n" + "#" * 80)
        print(f"QUESTION: {q}")
        print(f"TARGET PAPER: {paper_id}")
        qa = analyze_query(q)
        print(f"INTENT: {qa.primary_intent.value}")
        print(f"REWRITTEN QUERY: {qa.retrieval_query}")
        print(f"PREFERRED SECTIONS: {qa.preferred_sections}")
        print("-" * 80)

        # 1. Test VectorRAG
        print("\n--- [VECTOR RAG] ---")
        t0 = time.perf_counter()
        v_res = v_service.query(q, [paper_id], top_k=3)
        v_time = (time.perf_counter() - t0) * 1000
        print(f"Answer: {v_res.answer}")
        print("Selected Evidence Chunks:")
        for c in v_res.retrieved_chunks[:3]:
            print(f"  * [{c.chunk_id} | Page {c.page} | Sec: {c.section}]: {c.text.strip().replace(chr(10), ' ')[:100]}...")
        print(f"Latency: {v_time:.1f}ms")

        # 2. Test HybridRAG
        print("\n--- [HYBRID RAG] ---")
        t0 = time.perf_counter()
        h_res = h_service.query(q, [paper_id], top_k=3, path_depth=2)
        h_time = (time.perf_counter() - t0) * 1000
        print(f"Answer: {h_res.answer}")
        print("Selected Evidence Chunks:")
        for c in h_res.combined_evidence[:3]:
            print(f"  * [{c.chunk_id} | Page {c.page} | Sec: {c.section} | Origin: {c.origin}]: {c.text.strip().replace(chr(10), ' ')[:100]}...")
        print(f"Latency: {h_time:.1f}ms")

if __name__ == "__main__":
    run_tests()
