"""
core/rag — Hybrid retrieval (Dense + BM25 + RRF), cross-encoder re-ranking, and Gemini LLM synthesis.
"""

from core.rag.llm_handler import generate_llm_response
from core.rag.reranker import get_cross_encoder, rerank_candidates, score_sentences
from core.rag.retriever import clear_bm25_cache, hybrid_search

__all__ = [
    "hybrid_search",
    "clear_bm25_cache",
    "get_cross_encoder",
    "rerank_candidates",
    "score_sentences",
    "generate_llm_response",
]
