"""
core/reranker.py — Cross-Encoder Re-ranker for Hybrid RAG.

Inspired by: https://github.com/abh2050/hybrid_rag_with_bm25_reranker
Re-scores candidate passages ordered by Reciprocal Rank Fusion (RRF) using the
cross-encoder ``cross-encoder/ms-marco-TinyBERT-L-2-v2``, which reads the query
and passage jointly. If the model cannot be loaded or is disabled, the RRF
fusion order is preserved unchanged.
"""

import math
import time
from typing import Any

from core.config import (
    CROSS_ENCODER_MODEL_NAME,
    ENABLE_RERANKING,
    RERANK_TOP_N,
)
from core.infra.logger import get_logger, timed
from core.infra.metrics import metrics

log = get_logger("reranker")

_cross_encoder_instance = None
_cross_encoder_load_attempted = False


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid mapping logits to (0, 1)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def get_cross_encoder():
    """Lazy singleton loader for the sentence-transformers CrossEncoder."""
    global _cross_encoder_instance, _cross_encoder_load_attempted
    if _cross_encoder_instance is not None:
        return _cross_encoder_instance

    if _cross_encoder_load_attempted:
        return None

    _cross_encoder_load_attempted = True
    try:
        from sentence_transformers import CrossEncoder

        log.info("Loading CrossEncoder model: %s", CROSS_ENCODER_MODEL_NAME)
        start = time.perf_counter()
        _cross_encoder_instance = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
        elapsed = (time.perf_counter() - start) * 1000
        log.info("CrossEncoder loaded successfully in %.1fms", elapsed)
        return _cross_encoder_instance
    except Exception as exc:
        log.warning(
            "Failed to load CrossEncoder (%s): %s. Preserving RRF fusion order.",
            CROSS_ENCODER_MODEL_NAME, exc,
        )
        return None


@timed
def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    top_n: int = RERANK_TOP_N,
) -> list[dict[str, Any]]:
    """Re-ranks RRF-ordered candidate chunks using CrossEncoder relevance scoring.

    If the cross-encoder is disabled, cannot be loaded, or fails at inference,
    the input RRF fusion order is preserved and ``cross_score`` is left ``None``.
    """
    if not candidates:
        return []

    start = time.perf_counter()
    ce = get_cross_encoder() if ENABLE_RERANKING else None

    if ce is not None:
        try:
            pairs = [[query, c.get("text", "")[:1200]] for c in candidates]
            scores = ce.predict(pairs)

            reranked = []
            for idx, c in enumerate(candidates):
                c_copy = dict(c)
                score_val = float(scores[idx])
                c_copy["cross_score"] = score_val
                c_copy["confidence"] = round(_sigmoid(score_val), 4)
                c_copy["reranked"] = True
                reranked.append(c_copy)

            reranked.sort(key=lambda x: x["cross_score"], reverse=True)
            elapsed = (time.perf_counter() - start) * 1000
            metrics.record("cross_encoder_rerank", elapsed, candidates_scored=len(candidates))
            log.info(
                "Cross-Encoder reranked %d candidates in %.1fms (top score=%.3f)",
                len(candidates), elapsed, reranked[0]["cross_score"] if reranked else 0.0,
            )
            return reranked[:top_n]
        except Exception as exc:
            log.warning(
                "Cross-encoder prediction failed: %s. Preserving RRF fusion order.", exc
            )

    # Preserve RRF fusion order when cross-encoder is unavailable
    ordered = sorted(
        candidates,
        key=lambda x: x.get("rrf_score", 0.0),
        reverse=True,
    ) if any("rrf_score" in c for c in candidates) else list(candidates)

    preserved = []
    for c in ordered[:top_n]:
        c_copy = dict(c)
        c_copy["cross_score"] = None
        c_copy["confidence"] = None
        c_copy["reranked"] = False
        preserved.append(c_copy)
    return preserved


def score_sentences(query: str, sentences: list[str]) -> list[tuple[float, str]]:
    """Scores individual sentences against the query using CrossEncoder or lexical overlap."""
    valid = [s.strip() for s in sentences if len(s.strip()) > 20]
    if not valid:
        return []

    ce = get_cross_encoder()
    if ce is not None:
        try:
            pairs = [[query, s[:400]] for s in valid]
            scores = ce.predict(pairs)
            scored = [(float(scores[i]), valid[i]) for i in range(len(valid))]
            scored.sort(key=lambda x: x[0], reverse=True)
            return scored
        except Exception as exc:
            log.debug("Sentence scoring via CrossEncoder failed: %s", exc)

    q_words = set(query.lower().split())
    scored = []
    for s in valid:
        s_words = set(s.lower().split())
        overlap = len(q_words.intersection(s_words))
        scored.append((float(overlap), s))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored
