"""
core/agents/workflow/evidence_verifier.py — Citation & Grounding Evidence Verification.

Checks that every node and edge references real evidence chunk IDs belonging to
the selected paper and computes supporting snippet lookups for UI citations.
"""

from typing import Any


def build_context_index(chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Maps compact evidence IDs (C1, C2, ...) to their chunk dict."""
    return {
        str(c["evidence_id"]).upper(): c
        for c in chunks
        if c.get("evidence_id")
    }


def verify_evidence_ids(
    evidence_ids: list[str],
    context_index: dict[str, dict[str, Any]],
    paper_id: str,
) -> tuple[list[str], list[str]]:
    """Partitions evidence IDs into ``(valid_ids, invalid_ids)`` for *paper_id*."""
    valid: list[str] = []
    invalid: list[str] = []
    for raw_id in evidence_ids or []:
        ev_id = str(raw_id).strip().upper()
        chunk = context_index.get(ev_id)
        if chunk is not None and chunk.get("paper_name") == paper_id:
            valid.append(ev_id)
        else:
            invalid.append(ev_id)
    return valid, invalid


def resolve_citations(
    graph: dict[str, Any],
    context_index: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolves unique evidence chunk references into UI-ready citations."""
    referenced: set[str] = set()
    for n in graph.get("nodes", []):
        referenced.update(str(e).upper() for e in n.get("evidence", []))
    for e in graph.get("edges", []):
        referenced.update(str(ev).upper() for ev in e.get("evidence", []))
    for r in graph.get("experimental_results", []):
        referenced.update(str(ev).upper() for ev in r.get("evidence", []))

    citations: list[dict[str, Any]] = []
    seen_paper_page: set[tuple[str, int]] = set()
    for ev_id in sorted(referenced, key=lambda x: (len(x), x)):
        c = context_index.get(ev_id)
        if not c:
            continue
        paper = c.get("paper_title", c.get("paper_name", "Paper"))
        page = int(c.get("page", 1))
        key = (paper, page)
        if key not in seen_paper_page:
            seen_paper_page.add(key)
            citations.append({
                "evidence_id": ev_id,
                "paper": paper,
                "page": page,
                "section": c.get("section", "General"),
                "cross_score": c.get("cross_score"),
                "rrf_score": c.get("rrf_score"),
                "reranked": c.get("reranked", False),
                "sources": c.get("sources", []),
                "snippet": " ".join(c.get("text", "").split())[:220],
            })
    return citations
