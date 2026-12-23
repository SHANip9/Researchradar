"""
core/retriever.py — Hybrid Retrieval Engine (Dense + BM25 + RRF + Cross-Encoder).

Inspired by: https://github.com/abh2050/hybrid_rag_with_bm25_reranker
Architecture:
  1. Dense Semantic Vector Search: ChromaDB with all-MiniLM-L6-v2 (HNSW cosine).
  2. Sparse Keyword Search: In-memory cached BM25Okapi (positive matches only).
  3. Reciprocal Rank Fusion (RRF, k=60): Merges dense and sparse rankings without
     requiring score calibration across retrieval signals.
  4. Cross-Encoder Re-ranking: Re-scores fused candidates using
     ms-marco-TinyBERT-L-2-v2. If unavailable or disabled, preserves RRF order.
"""

import hashlib
import re
import threading
import time
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from core.config import (
    ENABLE_HYBRID_SEARCH,
    RERANK_TOP_N,
    RRF_K,
    TOP_K_RETRIEVAL,
)
from core.ingestion.embedder import embed_query
from core.infra.logger import get_logger, timed
from core.infra.metrics import metrics
from core.rag.reranker import rerank_candidates
from core.ingestion.vector_store import get_all_chunks, semantic_query

log = get_logger("retriever")

# ─── BM25 Cache (thread-safe; stores model + chunks to avoid DB reloads) ─
_bm25_cache: dict[str, dict[str, Any]] = {}
_bm25_lock = threading.Lock()


def clear_bm25_cache() -> None:
    """Clears the in-memory BM25 index cache (call after corpus changes)."""
    with _bm25_lock:
        _bm25_cache.clear()
    log.debug("BM25 cache cleared")


# ─── Hybrid Search with RRF + Cross-Encoder Re-ranking ───────
@timed
def hybrid_search(
    query: str,
    top_k: int = RERANK_TOP_N,
    paper_filter: str | None = None,
) -> list[dict]:
    """Executes hybrid retrieval: dense + BM25 -> RRF -> cross-encoder re-ranking."""
    start = time.perf_counter()
    n_retrieve = max(top_k * 3, TOP_K_RETRIEVAL)

    candidates_by_id: dict[str, dict[str, Any]] = {}

    # ─── 1. Dense Vector Search (ChromaDB) ────────────────────
    query_emb = embed_query(query)
    semantic_res = semantic_query(
        query_embedding=query_emb.tolist(),
        n_results=n_retrieve,
        paper_filter=paper_filter,
    )
    vector_chunks = _parse_semantic_results(semantic_res)

    for idx, chunk in enumerate(vector_chunks):
        rank = idx + 1  # 1-based rank for RRF
        cid = chunk["id"]
        dist = float(chunk.get("distance", 1.0))
        sim = float(max(0.0, min(1.0, 1.0 - dist)))

        chunk_data = dict(chunk)
        chunk_data["vector_score"] = round(sim, 4)
        chunk_data["vector_rank"] = rank
        chunk_data["bm25_score"] = 0.0
        chunk_data["bm25_rank"] = None
        chunk_data["rrf_score"] = 1.0 / (RRF_K + rank)
        chunk_data["sources"] = ["Vector"]
        candidates_by_id[cid] = chunk_data

    # ─── 2. Sparse Keyword Search (BM25Okapi) ─────────────────
    if ENABLE_HYBRID_SEARCH:
        bm25_results = _bm25_search_scored(query, n_retrieve, paper_filter)
        for rank, score, chunk in bm25_results:  # rank is already 1-based
            cid = chunk["id"]
            rrf_contrib = 1.0 / (RRF_K + rank)
            if cid in candidates_by_id:
                candidates_by_id[cid]["bm25_score"] = score
                candidates_by_id[cid]["bm25_rank"] = rank
                candidates_by_id[cid]["rrf_score"] += rrf_contrib
                if "BM25" not in candidates_by_id[cid]["sources"]:
                    candidates_by_id[cid]["sources"].append("BM25")
            else:
                chunk_data = dict(chunk)
                chunk_data["vector_score"] = 0.0
                chunk_data["vector_rank"] = None
                chunk_data["bm25_score"] = score
                chunk_data["bm25_rank"] = rank
                chunk_data["rrf_score"] = rrf_contrib
                chunk_data["sources"] = ["BM25"]
                candidates_by_id[cid] = chunk_data

    if not candidates_by_id:
        log.warning("Hybrid search returned 0 candidates for query: %s", query[:60])
        return []

    # ─── 3. Reciprocal Rank Fusion Ordering (k = RRF_K) ───────
    fused_candidates = sorted(
        candidates_by_id.values(),
        key=lambda c: (
            c.get("rrf_score", 0.0),
            c.get("vector_score", 0.0),
            c.get("bm25_score", 0.0),
        ),
        reverse=True,
    )
    for rrf_rank, cand in enumerate(fused_candidates, start=1):
        cand["rrf_score"] = round(float(cand["rrf_score"]), 6)
        cand["rrf_rank"] = rrf_rank

    # ─── 4. Cross-Encoder Re-ranking (falls back to RRF order) ─
    results = rerank_candidates(query, fused_candidates, top_n=top_k)

    elapsed = (time.perf_counter() - start) * 1000
    metrics.record("hybrid_search", elapsed, chunks_returned=len(results))
    log.info(
        "Hybrid search completed in %.1fms: %d fused candidates (RRF k=%d) -> %d chunks",
        elapsed, len(fused_candidates), RRF_K, len(results),
    )
    return results


# ─── Internal Helpers ─────────────────────────────────────────
def _parse_semantic_results(result: dict) -> list[dict]:
    """Converts raw ChromaDB query results into a flat chunk list."""
    chunks: list[dict] = []
    docs_group = result.get("documents") or [[]]
    ids_group = result.get("ids") or [[]]
    metas_group = result.get("metadatas") or [[]]
    dists_group = result.get("distances") or [[]]

    if not docs_group or not docs_group[0]:
        return chunks

    docs = docs_group[0]
    ids = ids_group[0] if ids_group else []
    metas = metas_group[0] if metas_group else []
    dists = dists_group[0] if dists_group else []

    for i in range(len(docs)):
        m = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
        dist = dists[i] if i < len(dists) and dists[i] is not None else 1.0
        cid = ids[i] if i < len(ids) and ids[i] else f"sem_{i}"
        chunks.append({
            "id": cid,
            "text": docs[i],
            "paper_name": m.get("paper_name", "unknown"),
            "paper_title": m.get("paper_title", "unknown"),
            "page": m.get("page", 1),
            "section": m.get("section", "Unknown"),
            "distance": dist,
        })
    return chunks


def _corpus_signature(chunks: list[dict]) -> str:
    """Computes a lightweight signature of chunk IDs for cache validation."""
    joined = "|".join(c.get("id", "") for c in chunks)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()


def _bm25_search_scored(
    query: str,
    max_results: int,
    paper_filter: str | None,
) -> list[tuple[int, float, dict]]:
    """Runs BM25 keyword search over the corpus.

    Returns:
        List of ``(1_based_rank, normalized_bm25_score, chunk_dict)`` tuples
        for chunks with strictly positive lexical scores.
    """
    cache_key = paper_filter or "__all__"
    with _bm25_lock:
        entry = _bm25_cache.get(cache_key)
    if entry is None:
        all_chunks = get_all_chunks(paper_name=paper_filter, include_embeddings=False)
        valid = [c for c in all_chunks if c.get("text", "").strip()]
        if not valid:
            return []
        corpus = [re.findall(r"\b\w+\b", c["text"].lower()) for c in valid]
        try:
            model = BM25Okapi(corpus)
        except Exception as exc:
            log.warning("BM25 index build failed: %s", exc)
            return []
        entry = {"model": model, "chunks": valid, "count": len(valid), "sig": _corpus_signature(valid)}
        with _bm25_lock:
            _bm25_cache[cache_key] = entry

    bm25, valid = entry["model"], entry["chunks"]

    tokens = re.findall(r"\b\w+\b", query.lower())
    if not tokens:
        return []

    try:
        scores = bm25.get_scores(tokens)
        sorted_indices = np.argsort(scores)[::-1]
        max_score = float(np.max(scores)) if len(scores) > 0 and np.max(scores) > 0 else 1.0

        ranked: list[tuple[int, float, dict]] = []
        for idx in sorted_indices:
            raw_s = float(scores[idx])
            if raw_s <= 0.0:
                break
            norm_s = round(raw_s / max_score, 4)
            ranked.append((len(ranked) + 1, norm_s, valid[idx]))
            if len(ranked) >= max_results:
                break
        return ranked
    except Exception as exc:
        log.warning("BM25 scoring failed: %s", exc)
        return []


def _bm25_search(
    query: str,
    max_results: int,
    paper_filter: str | None,
) -> list[tuple[int, dict]]:
    """Backward-compatibility wrapper returning ``(1_based_rank, chunk_dict)``."""
    scored = _bm25_search_scored(query, max_results, paper_filter)
    return [(rank, chunk) for rank, _, chunk in scored]
