"""
core/agents/workflow/context_builder.py — Stage 4: Multi-Query Retrieval & Context Expansion.

Executes planned subqueries via the existing hybrid_search pipeline, deduplicates
chunks while counting subquery coverage, applies section-aware re-ranking, expands
neighboring chunks in reading order, enforces a character budget, and assigns
compact evidence IDs (C1, C2, ...) mapped to real ChromaDB chunk metadata.
"""

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from core.agents.workflow.section_ranker import rank_chunks_section_aware
from core.config import ENABLE_RERANKING
from core.infra.logger import get_logger
from core.ingestion.embedder import get_embed_model
from core.ingestion.vector_store import get_all_chunks, get_collection
from core.rag.reranker import get_cross_encoder
from core.rag.retriever import hybrid_search

log = get_logger("workflow.context")

_MAX_CONTEXT_CHARS = 14000
_MAX_SELECTED_CHUNKS = 14


def detect_figure_references(chunks: list[dict[str, Any]]) -> list[str]:
    """Detects figure mentions (e.g., 'Figure 3', 'Fig. 2') to warn about visual-only details."""
    refs: set[str] = set()
    for c in chunks:
        for match in re.findall(r"\b(?:Figure|Fig\.?)\s*\d+\b", c.get("text", ""), re.IGNORECASE):
            normalized = re.sub(r"\s+", " ", match).replace("Fig ", "Figure ").replace("Fig. ", "Figure ").title()
            refs.add(normalized)
    return sorted(refs)[:8]


def _retrieve_subqueries(
    subqueries: list[str],
    paper_id: str,
    per_query_k: int = 5,
) -> list[dict[str, Any]]:
    """Runs hybrid_search for each subquery (parallelized after model warm-up)."""
    if not subqueries:
        return []

    # Warm lazy singletons on main thread to avoid duplicate concurrent loads
    try:
        get_collection()
        get_embed_model()
        if ENABLE_RERANKING:
            get_cross_encoder()
    except Exception:
        pass

    merged: dict[str, dict[str, Any]] = {}

    def _run_one(q: str) -> list[dict[str, Any]]:
        return hybrid_search(q, top_k=per_query_k, paper_filter=paper_id)

    max_workers = min(4, len(subqueries))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_run_one, q): q for q in subqueries}
        for fut in as_completed(futures):
            try:
                hits = fut.result()
            except Exception as exc:
                log.warning("Subquery retrieval failed: %s", exc)
                continue
            for h in hits:
                cid = h.get("id")
                if not cid:
                    continue
                if cid not in merged:
                    item = dict(h)
                    item["subquery_hits"] = 1
                    merged[cid] = item
                else:
                    merged[cid]["subquery_hits"] += 1
                    if float(h.get("rrf_score", 0.0) or 0.0) > float(merged[cid].get("rrf_score", 0.0) or 0.0):
                        merged[cid]["rrf_score"] = h.get("rrf_score")
                    if h.get("confidence") is not None:
                        prev_conf = merged[cid].get("confidence")
                        if prev_conf is None or float(h["confidence"]) > float(prev_conf):
                            merged[cid]["confidence"] = h["confidence"]
                            merged[cid]["cross_score"] = h.get("cross_score")

    return list(merged.values())


def _expand_neighbors(
    selected: list[dict[str, Any]],
    paper_id: str,
    max_neighbors: int = 4,
) -> list[dict[str, Any]]:
    """Adds immediate previous/next chunks when a top chunk references surrounding text."""
    if not selected:
        return []
    trigger = re.compile(r"\b(?:subsequently|previous|following|above|below|next|furthermore|then|as shown|fusion module)\b", re.IGNORECASE)
    needs_expansion = [c for c in selected[:5] if trigger.search(c.get("text", ""))]
    if not needs_expansion:
        return selected

    all_paper_chunks = get_all_chunks(paper_name=paper_id, include_embeddings=False)
    if not all_paper_chunks:
        return selected

    ordered = sorted(all_paper_chunks, key=lambda c: (int(c.get("page", 1)), str(c.get("id", ""))))
    index_by_id = {c["id"]: i for i, c in enumerate(ordered)}
    existing_ids = {c["id"] for c in selected}
    added: list[dict[str, Any]] = []

    for c in needs_expansion:
        if len(added) >= max_neighbors:
            break
        pos = index_by_id.get(c["id"])
        if pos is None:
            continue
        for neighbor_pos in (pos - 1, pos + 1):
            if 0 <= neighbor_pos < len(ordered):
                nb = ordered[neighbor_pos]
                if nb["id"] not in existing_ids and (nb.get("section") or "").lower() != "references":
                    nb_copy = dict(nb)
                    nb_copy.pop("embedding", None)
                    nb_copy["is_neighbor"] = True
                    nb_copy["score_final"] = round(max(0.0, float(c.get("score_final", 0.5)) - 0.15), 4)
                    added.append(nb_copy)
                    existing_ids.add(nb["id"])
                    if len(added) >= max_neighbors:
                        break

    return selected + added


def _assign_evidence_ids(chunks: list[dict[str, Any]], start_index: int = 1) -> list[dict[str, Any]]:
    """Assigns compact C1, C2, ... evidence IDs and respects context char budget."""
    budgeted: list[dict[str, Any]] = []
    total_chars = 0
    ev_idx = start_index
    for c in chunks:
        text = c.get("text", "")
        if not text.strip():
            continue
        if len(budgeted) >= _MAX_SELECTED_CHUNKS:
            break
        if total_chars + len(text) > _MAX_CONTEXT_CHARS and len(budgeted) >= 4:
            continue
        item = dict(c)
        item["evidence_id"] = f"C{ev_idx}"
        budgeted.append(item)
        total_chars += len(text)
        ev_idx += 1
    return budgeted


def build_workflow_context(
    query: str,
    intent_info: dict[str, Any],
    subqueries: list[str],
    paper_id: str,
    per_query_k: int = 5,
) -> list[dict[str, Any]]:
    """Full Stage 4 context builder returning evidence-tagged ranked chunks."""
    raw_chunks = _retrieve_subqueries(subqueries, paper_id=paper_id, per_query_k=per_query_k)
    if not raw_chunks:
        return []

    ranked = rank_chunks_section_aware(
        chunks=raw_chunks,
        intent_info=intent_info,
        query=query,
        total_subqueries=len(subqueries),
    )
    top_chunks = ranked[:10]
    expanded = _expand_neighbors(top_chunks, paper_id=paper_id, max_neighbors=4)
    return _assign_evidence_ids(expanded, start_index=1)


def merge_additional_evidence(
    existing_chunks: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    paper_id: str,
    intent_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """Retrieves targeted additional chunks for validation issues during self-correction."""
    targeted_queries: list[str] = []
    for issue in issues[:4]:
        hint = str(issue.get("query_hint") or issue.get("message") or "").strip()
        if hint:
            targeted_queries.append(hint)
    if not targeted_queries:
        return existing_chunks

    new_hits = _retrieve_subqueries(targeted_queries, paper_id=paper_id, per_query_k=3)
    existing_ids = {c.get("id") for c in existing_chunks}
    fresh = [c for c in new_hits if c.get("id") not in existing_ids]
    if not fresh:
        return existing_chunks

    ranked_fresh = rank_chunks_section_aware(
        chunks=fresh,
        intent_info=intent_info,
        query=" ".join(targeted_queries),
        total_subqueries=len(targeted_queries),
    )[:4]
    next_idx = len(existing_chunks) + 1
    tagged = _assign_evidence_ids(ranked_fresh, start_index=next_idx)
    return existing_chunks + tagged
