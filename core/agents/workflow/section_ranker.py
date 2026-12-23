"""
core/agents/workflow/section_ranker.py — Stage 4: Section-Aware Re-ranking.

Scores deduplicated chunks across four normalized [0, 1] dimensions:
    S_final = 0.55 * S_hybrid + 0.25 * S_section + 0.10 * S_coverage + 0.10 * S_context

Note: Starting weights per design specification (not yet empirically tuned).
Excludes References sections by default.
"""

import re
from typing import Any

# Section priority weights in [0, 1] per intent
_SECTION_WEIGHTS: dict[str, dict[str, float]] = {
    "MODEL_ARCHITECTURE": {
        "system architecture": 1.0,
        "methodology": 1.0,
        "methods": 0.95,
        "approach": 0.95,
        "background": 0.45,
        "abstract": 0.55,
        "experiments": 0.50,
        "evaluation": 0.50,
        "results": 0.45,
        "introduction": 0.30,
        "related work": 0.25,
        "discussion": 0.35,
        "limitations": 0.25,
        "conclusion": 0.25,
        "future work": 0.15,
    },
    "RESEARCH_MOTIVATION": {
        "abstract": 1.0,
        "introduction": 1.0,
        "related work": 0.80,
        "background": 0.75,
        "limitations": 0.85,
        "conclusion": 0.85,
        "methodology": 0.55,
        "methods": 0.55,
        "approach": 0.55,
        "results": 0.55,
        "discussion": 0.65,
        "future work": 0.60,
        "system architecture": 0.35,
        "experiments": 0.45,
        "evaluation": 0.45,
    },
    "EXPERIMENTAL_SETUP": {
        "experiments": 1.0,
        "evaluation": 1.0,
        "results": 1.0,
        "discussion": 0.75,
        "limitations": 0.75,
        "methodology": 0.55,
        "methods": 0.55,
        "abstract": 0.50,
        "conclusion": 0.55,
        "introduction": 0.30,
        "related work": 0.25,
    },
}

_DEFAULT_WEIGHTS: dict[str, float] = {
    "abstract": 0.75,
    "introduction": 0.65,
    "methodology": 1.0,
    "methods": 0.95,
    "system architecture": 0.95,
    "approach": 0.95,
    "experiments": 0.75,
    "evaluation": 0.75,
    "results": 0.75,
    "discussion": 0.55,
    "limitations": 0.55,
    "conclusion": 0.55,
    "background": 0.45,
    "related work": 0.35,
    "future work": 0.30,
}

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "how", "what", "why", "into", "paper", "proposed", "model", "workflow",
    "generate", "explain", "show", "give", "method", "approach", "using",
}


def section_priority(section: str, intent: str) -> float:
    """Returns normalized section relevance in [0, 1] for the given intent."""
    sec_norm = (section or "").strip().lower()
    if sec_norm == "references":
        return 0.0
    table = _SECTION_WEIGHTS.get(intent, _DEFAULT_WEIGHTS)
    return table.get(sec_norm, 0.50)


def _normalize_scores(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [1.0 if hi > 0 else 0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def _raw_hybrid_signal(chunk: dict[str, Any]) -> float:
    """Extracts the strongest normalized hybrid retrieval signal for a chunk."""
    if chunk.get("confidence") is not None:
        return float(chunk["confidence"])
    if chunk.get("rrf_score") is not None:
        return float(chunk["rrf_score"])
    return float(chunk.get("vector_score", 0.0) or 0.0)


def rank_chunks_section_aware(
    chunks: list[dict[str, Any]],
    intent_info: dict[str, Any],
    query: str,
    total_subqueries: int,
) -> list[dict[str, Any]]:
    """Filters References and sorts chunks using the 4-factor weighted score."""
    intent = intent_info.get("intent", "METHODOLOGY")
    target = str(intent_info.get("target") or "")

    filtered = [
        c for c in chunks
        if (c.get("section") or "").strip().lower() != "references"
    ]
    if not filtered:
        filtered = list(chunks)
    if not filtered:
        return []

    raw_hybrids = [_raw_hybrid_signal(c) for c in filtered]
    norm_hybrids = _normalize_scores(raw_hybrids)

    query_terms = {
        w for w in re.findall(r"\b[a-zA-Z0-9]{3,}\b", f"{query} {target}".lower())
        if w not in _STOPWORDS
    }
    denom_subq = max(total_subqueries, 1)

    ranked: list[dict[str, Any]] = []
    for idx, c in enumerate(filtered):
        s_hybrid = norm_hybrids[idx]
        s_section = section_priority(c.get("section", ""), intent)
        # Boost chunks containing figure/architecture captions for architecture intents
        text_low = (c.get("text") or "").lower()
        if intent == "MODEL_ARCHITECTURE" and re.search(r"\b(?:fig(?:ure)?\.?\s*\d+|architecture|overview|pipeline)\b", text_low):
            s_section = min(1.0, s_section + 0.10)

        hits = int(c.get("subquery_hits", 1))
        s_coverage = min(1.0, hits / denom_subq)

        if query_terms:
            c_words = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", text_low))
            s_context = len(query_terms.intersection(c_words)) / len(query_terms)
        else:
            s_context = 0.5

        s_final = (
            0.55 * s_hybrid
            + 0.25 * s_section
            + 0.10 * s_coverage
            + 0.10 * s_context
        )

        item = dict(c)
        item["score_hybrid"] = round(s_hybrid, 4)
        item["score_section"] = round(s_section, 4)
        item["score_coverage"] = round(s_coverage, 4)
        item["score_context"] = round(s_context, 4)
        item["score_final"] = round(s_final, 4)
        ranked.append(item)

    ranked.sort(key=lambda x: x["score_final"], reverse=True)
    return ranked
