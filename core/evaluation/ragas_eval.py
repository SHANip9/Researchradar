"""
core/ragas_eval.py — RAGAS-Style Proxy Evaluation Module for ResearchRadar.

Computes local, reference-free monitoring scores inspired by RAGAS:
  1. Faithfulness (proxy): Each extracted claim is scored as
       0.65 * cross_encoder_relevance + 0.35 * word_overlap
     (falling back to word_overlap when the cross-encoder is unavailable).
     Scores >= 0.70 count as 1.0, >= 0.45 as 0.75, otherwise 0.0.
     Limitation: the cross-encoder measures relevance, NOT logical entailment.
  2. Answer Relevance (proxy): Combines embedding cosine similarity and
     cross-encoder relevance (when available) with a short-answer length factor.
  3. Context Precision (proxy): Average precision (AP@K) over retrieved chunks
     flagged as relevant by cross-encoder, vector, or BM25 thresholds.
  4. Context Recall (proxy): Share of discriminative query keywords found in
     the retrieved passages.
  5. Composite Score (0-100):
       100 * (0.35 * faithfulness + 0.25 * answer_relevance
              + 0.25 * context_precision + 0.15 * context_recall)

These are heuristic monitoring proxies, not a benchmark with human labels.
"""

import re
import time
from typing import Any

import numpy as np

from core.ingestion.embedder import embed_query
from core.infra.logger import get_logger, timed
from core.infra.metrics import metrics
from core.rag.reranker import _sigmoid, get_cross_encoder

from core.theme import PALETTE

log = get_logger("ragas_eval")


class RAGASEvaluator:
    """In-memory tracker recording proxy evaluation scores across the session."""

    def __init__(self) -> None:
        self.history: list[dict[str, Any]] = []

    def log_evaluation(self, eval_data: dict[str, Any]) -> None:
        """Appends one evaluation record to session history."""
        self.history.append({
            "timestamp": time.time(),
            "query": eval_data.get("query", "")[:80],
            "faithfulness": eval_data.get("faithfulness", 0.0),
            "answer_relevance": eval_data.get("answer_relevance", 0.0),
            "context_precision": eval_data.get("context_precision", 0.0),
            "context_recall": eval_data.get("context_recall", 0.0),
            "ragas_score": eval_data.get("ragas_score", 0.0),
            "quality_tier": eval_data.get("quality_tier", "Tier B"),
            "total_claims": eval_data.get("total_claims", 0),
            "verified_claims": eval_data.get("verified_claims", 0),
        })

    def get_summary(self) -> dict[str, Any]:
        """Returns session-wide average proxy metrics."""
        if not self.history:
            return {
                "count": 0,
                "avg_ragas_score": 0.0,
                "avg_faithfulness": 0.0,
                "avg_answer_relevance": 0.0,
                "avg_context_precision": 0.0,
                "avg_context_recall": 0.0,
                "high_faithfulness_rate": 0.0,
            }

        n = len(self.history)
        high_faith = sum(1 for h in self.history if h["faithfulness"] >= 0.85)
        return {
            "count": n,
            "avg_ragas_score": round(float(np.mean([h["ragas_score"] for h in self.history])), 1),
            "avg_faithfulness": round(float(np.mean([h["faithfulness"] for h in self.history])) * 100, 1),
            "avg_answer_relevance": round(float(np.mean([h["answer_relevance"] for h in self.history])) * 100, 1),
            "avg_context_precision": round(float(np.mean([h["context_precision"] for h in self.history])) * 100, 1),
            "avg_context_recall": round(float(np.mean([h["context_recall"] for h in self.history])) * 100, 1),
            "high_faithfulness_rate": round((high_faith / n) * 100, 1),
        }

    def clear(self) -> None:
        """Clears session evaluation history."""
        self.history.clear()


ragas_tracker = RAGASEvaluator()


def _extract_atomic_claims(text: str) -> list[str]:
    """Splits a response into candidate claim sentences, skipping markdown chrome."""
    clean_lines: list[str] = []
    in_code_block = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        if (
            not stripped
            or stripped.startswith("#")
            or stripped.startswith("---")
            or stripped.startswith("===")
            or stripped.startswith("|")
        ):
            continue
        cleaned = re.sub(r"^[-*•\d\.\>\s]+", "", stripped).strip()
        if len(cleaned) > 25:
            clean_lines.append(cleaned)

    full_cleaned = " ".join(clean_lines)
    raw_sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", full_cleaned)
        if len(s.strip()) > 30
    ]

    meta_stops = (
        "offline fallback mode",
        "no language-model reasoning was performed",
        "configure a valid",
        "source verification note",
        "refer to the verified",
    )
    return [
        s for s in raw_sentences
        if not any(m in s.lower() for m in meta_stops)
    ][:12]


def compute_faithfulness(
    claims: list[str],
    context_chunks: list[dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    """Computes proxy faithfulness using cross-encoder relevance and word overlap.

    Note: The cross-encoder estimates query-passage relevance, not logical entailment.
    """
    if not claims:
        return 0.0, []

    if not context_chunks:
        return 0.0, [
            {
                "claim": c[:140] + ("..." if len(c) > 140 else ""),
                "status": "UNGROUNDED",
                "confidence": 0.0,
                "paper": "None",
                "page": 0,
                "supporting_snippet": "",
            }
            for c in claims
        ]

    context_sentences: list[tuple[str, int, str]] = []
    for c in context_chunks:
        title = c.get("paper_title", c.get("paper_name", "Paper"))
        page = c.get("page", 1)
        raw_text = re.sub(r"\s+", " ", c.get("text", "")).strip()
        for s in re.split(r"(?<=[.!?])\s+", raw_text):
            s = s.strip()
            if len(s) > 20:
                context_sentences.append((title, page, s))

    if not context_sentences:
        return 0.0, []

    ce = get_cross_encoder()
    all_words_in_context = set(
        re.findall(r"\b[a-zA-Z0-9]{3,}\b", " ".join(cs[2] for cs in context_sentences).lower())
    )

    claim_records: list[dict[str, Any]] = []
    grounded_weights: list[float] = []

    for claim in claims:
        claim_words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", claim.lower()))
        scored_lex = []
        for idx, (t, p, s) in enumerate(context_sentences):
            s_words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", s.lower()))
            scored_lex.append((len(claim_words.intersection(s_words)), idx))
        scored_lex.sort(key=lambda x: x[0], reverse=True)
        top_candidates = [context_sentences[idx] for _, idx in scored_lex[:10]]

        best_title, best_page, best_sentence = top_candidates[0]
        ce_relevance: float | None = None

        if ce is not None and top_candidates:
            try:
                pairs = [[claim, cs[2][:350]] for cs in top_candidates]
                ce_scores = ce.predict(pairs)
                best_idx = int(np.argmax(ce_scores))
                ce_relevance = _sigmoid(float(ce_scores[best_idx]))
                best_title, best_page, best_sentence = top_candidates[best_idx]
            except Exception as exc:
                log.debug("CrossEncoder claim scoring fallback: %s", exc)

        lex_overlap_ratio = len(claim_words.intersection(all_words_in_context)) / max(len(claim_words), 1)

        if ce_relevance is not None:
            final_confidence = 0.65 * ce_relevance + 0.35 * lex_overlap_ratio
        else:
            final_confidence = lex_overlap_ratio

        if final_confidence >= 0.70:
            status = "HIGH_OVERLAP"
            weight = 1.0
        elif final_confidence >= 0.45:
            status = "MODERATE_OVERLAP"
            weight = 0.75
        else:
            status = "LOW_OVERLAP"
            weight = 0.0

        grounded_weights.append(weight)
        claim_records.append({
            "claim": claim[:140] + ("..." if len(claim) > 140 else ""),
            "status": status,
            "confidence": round(float(final_confidence), 3),
            "paper": best_title,
            "page": best_page,
            "supporting_snippet": (
                best_sentence[:120] + ("..." if len(best_sentence) > 120 else "")
            ),
        })

    faithfulness = float(np.mean(grounded_weights)) if grounded_weights else 0.0
    return round(faithfulness, 4), claim_records


def compute_answer_relevance(query: str, response_text: str) -> float:
    """Computes proxy answer relevance using embedding cosine similarity and optional cross-encoder."""
    if not query.strip() or not response_text.strip():
        return 0.0

    lead_body = re.sub(r"#+.*", "", response_text)
    lead_body = re.sub(r"\s+", " ", lead_body).strip()[:450]
    if not lead_body:
        return 0.0

    cos_sim: float | None = None
    try:
        q_emb = embed_query(query)
        a_emb = embed_query(lead_body)
        cos_sim = max(0.0, min(1.0, float(np.dot(q_emb, a_emb))))
    except Exception as exc:
        log.debug("Embedding relevance fallback: %s", exc)

    ce = get_cross_encoder()
    ce_prob: float | None = None
    if ce is not None:
        try:
            score = float(ce.predict([(query, lead_body[:350])])[0])
            ce_prob = _sigmoid(score)
        except Exception as exc:
            log.debug("CrossEncoder relevance fallback: %s", exc)

    if cos_sim is not None and ce_prob is not None:
        base_rel = 0.5 * cos_sim + 0.5 * ce_prob
    elif cos_sim is not None:
        base_rel = cos_sim
    elif ce_prob is not None:
        base_rel = ce_prob
    else:
        q_words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", query.lower()))
        a_words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", lead_body.lower()))
        base_rel = len(q_words.intersection(a_words)) / max(len(q_words), 1)

    word_count = len(response_text.split())
    length_penalty = 1.0 if word_count >= 60 else max(0.5, word_count / 60.0)
    return round(float(min(1.0, max(0.0, base_rel * length_penalty))), 4)


def compute_context_precision(
    query: str,
    context_chunks: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    """Computes proxy context precision (AP@K) across retrieved chunks."""
    if not context_chunks:
        return 0.0, {}

    k = len(context_chunks)
    relevance_flags: list[int] = []
    vector_count = 0
    bm25_count = 0
    hybrid_count = 0

    for c in context_chunks:
        sources = c.get("sources", [])
        if "Vector" in sources and "BM25" in sources:
            hybrid_count += 1
        elif "Vector" in sources:
            vector_count += 1
        elif "BM25" in sources:
            bm25_count += 1

        cross_s = c.get("cross_score")
        vec_s = float(c.get("vector_score", 0.0) or 0.0)
        bm25_s = float(c.get("bm25_score", 0.0) or 0.0)

        if cross_s is not None:
            is_rel = float(cross_s) >= -1.5
        else:
            is_rel = (vec_s >= 0.35) or (bm25_s > 0.10)
        relevance_flags.append(1 if is_rel else 0)

    running_rel = 0
    precisions_at_k: list[float] = []
    for rank_idx, rel in enumerate(relevance_flags):
        if rel == 1:
            running_rel += 1
            precisions_at_k.append(running_rel / (rank_idx + 1))

    ap = float(np.mean(precisions_at_k)) if precisions_at_k else 0.0
    rel_count = sum(relevance_flags)
    non_rel = k - rel_count

    provenance_stats = {
        "total_chunks": k,
        "relevant_chunks": rel_count,
        "signal_to_noise_ratio": round(rel_count / non_rel, 2) if non_rel > 0 else float(rel_count),
        "vector_only_count": vector_count,
        "bm25_only_count": bm25_count,
        "hybrid_both_count": hybrid_count,
        "top_rank_source": "+".join(context_chunks[0].get("sources", ["Hybrid"])) if context_chunks else "None",
    }
    return round(float(min(1.0, max(0.0, ap))), 4), provenance_stats


def compute_context_recall(query: str, context_chunks: list[dict[str, Any]]) -> float:
    """Computes proxy context recall as the share of query keywords found in retrieved text."""
    if not query.strip() or not context_chunks:
        return 0.0

    stop_words = {
        "what", "is", "are", "the", "and", "in", "to", "a", "for", "that", "this",
        "we", "with", "on", "as", "by", "from", "at", "which", "can", "paper",
        "explain", "me", "how", "why", "does", "tell", "about", "show", "give",
        "describe", "please", "could", "model",
    }
    words = re.findall(r"\b[a-zA-Z0-9]{3,}\b", query.lower())
    key_terms = [w for w in words if w not in stop_words] or words
    if not key_terms:
        return 0.0

    full_context_text = " ".join(c.get("text", "").lower() for c in context_chunks)
    found_count = sum(1 for term in key_terms if term in full_context_text)
    return round(float(min(1.0, max(0.0, found_count / len(key_terms)))), 4)


@timed
def evaluate_rag_response(
    query: str,
    response_text: str,
    context_chunks: list[dict[str, Any]],
    tracker: RAGASEvaluator | None = None,
) -> dict[str, Any]:
    """Runs all four RAGAS-style proxy metrics and logs the composite score."""
    start = time.perf_counter()

    claims = _extract_atomic_claims(response_text)
    faithfulness, claim_records = compute_faithfulness(claims, context_chunks)
    answer_relevance = compute_answer_relevance(query, response_text)
    context_precision, prov_stats = compute_context_precision(query, context_chunks)
    context_recall = compute_context_recall(query, context_chunks)

    composite_score = round(
        float(
            min(
                100.0,
                max(
                    0.0,
                    100.0 * (
                        0.35 * faithfulness
                        + 0.25 * answer_relevance
                        + 0.25 * context_precision
                        + 0.15 * context_recall
                    ),
                ),
            )
        ),
        1,
    )

    if composite_score >= 90.0:
        quality_tier = "Tier S (Very High Proxy Score)"
        tier_color = PALETTE["green"]
    elif composite_score >= 80.0:
        quality_tier = "Tier A (High Proxy Score)"
        tier_color = PALETTE["blue"]
    elif composite_score >= 70.0:
        quality_tier = "Tier B (Moderate Proxy Score)"
        tier_color = PALETTE["amber"]
    else:
        quality_tier = "Tier C (Low Proxy Score)"
        tier_color = PALETTE["red"]

    elapsed = (time.perf_counter() - start) * 1000
    metrics.record("ragas_evaluation", elapsed, composite_score=composite_score)
    log.info("RAGAS-style proxy eval completed in %.1fms | Score: %.1f | %s", elapsed, composite_score, quality_tier)

    eval_result = {
        "query": query,
        "ragas_score": composite_score,
        "quality_tier": quality_tier,
        "tier_color": tier_color,
        "faithfulness": faithfulness,
        "answer_relevance": answer_relevance,
        "context_precision": context_precision,
        "context_recall": context_recall,
        "total_claims": len(claims),
        "verified_claims": sum(1 for c in claim_records if c["status"] == "HIGH_OVERLAP"),
        "supported_claims": sum(1 for c in claim_records if c["status"] == "MODERATE_OVERLAP"),
        "extrapolated_claims": sum(1 for c in claim_records if c["status"] == "LOW_OVERLAP"),
        "claims_audit": claim_records,
        "retrieval_provenance": prov_stats,
        "radar_data": {
            "Faithfulness": round(faithfulness * 100, 1),
            "Answer Relevance": round(answer_relevance * 100, 1),
            "Context Precision": round(context_precision * 100, 1),
            "Context Recall": round(context_recall * 100, 1),
        },
        "evaluation_time_ms": round(elapsed, 1),
    }

    active_tracker = tracker if tracker is not None else ragas_tracker
    active_tracker.log_evaluation(eval_result)
    return eval_result
