"""
core/agents/workflow/information_extractor.py — Stage 5: Structured JSON Extraction.

Calls Google Gemini in JSON mode to extract nodes, edges, experimental results,
limitations, and missing information grounded exclusively in evidence chunks.
Also supports graph repair and follow-up modification over cached JSON.
"""

import json
from typing import Any

from core.agents.workflow.prompts import (
    WORKFLOW_EXTRACTOR_SYSTEM_PROMPT,
    WORKFLOW_FOLLOWUP_SYSTEM_PROMPT,
    WORKFLOW_REPAIR_SYSTEM_PROMPT,
)
from core.agents.workflow.schemas import extract_json_object
from core.rag.llm_handler import call_gemini_text


def format_evidence_context(chunks: list[dict[str, Any]]) -> str:
    """Formats evidence chunks with compact IDs (C1, C2, ...) for grounded extraction."""
    blocks: list[str] = []
    for c in chunks:
        ev_id = c.get("evidence_id", "C?")
        paper = c.get("paper_title", c.get("paper_name", "Paper"))
        page = c.get("page", 1)
        sec = c.get("section", "General")
        blocks.append(
            f"[{ev_id}] Paper: {paper} | Page: {page} | Section: {sec}\n"
            f"{c.get('text', '').strip()}"
        )
    return "\n\n---\n\n".join(blocks)


def extract_structured_graph(
    query: str,
    intent_info: dict[str, Any],
    paper_id: str,
    chunks: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str, str | None]:
    """Extracts the initial intermediate workflow JSON graph."""
    context_text = format_evidence_context(chunks)
    paper_title = chunks[0].get("paper_title", paper_id) if chunks else paper_id
    user_prompt = (
        f"USER QUERY: {query}\n"
        f"CLASSIFIED INTENT: {intent_info.get('intent', 'METHODOLOGY')}\n"
        f"TARGET: {intent_info.get('target', 'proposed method')}\n"
        f"DETAIL LEVEL: {intent_info.get('detail_level', 'standard')}\n"
        f"DIAGRAM TYPE: {intent_info.get('diagram_type', 'process_flowchart')}\n"
        f"SELECTED PAPER: {paper_title} ({paper_id})\n\n"
        f"RETRIEVED EVIDENCE CHUNKS:\n{context_text}\n\n"
        "Extract the grounded workflow JSON now."
    )
    raw, model_used, err = call_gemini_text(
        system_prompt=WORKFLOW_EXTRACTOR_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_mime_type="application/json",
        temperature=0.1,
        max_output_tokens=3000,
    )
    parsed = extract_json_object(raw)
    if parsed is None:
        return None, model_used, err or "could not parse structured workflow JSON"
    return parsed, model_used, None


def repair_structured_graph(
    graph: dict[str, Any],
    issues: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    intent_info: dict[str, Any],
) -> tuple[dict[str, Any] | None, str, str | None]:
    """Repairs a workflow JSON graph using validation issues and refreshed evidence."""
    context_text = format_evidence_context(chunks)
    user_prompt = (
        f"INTENT: {intent_info.get('intent', 'METHODOLOGY')}\n\n"
        f"VALIDATION ISSUES TO FIX:\n{json.dumps(issues, indent=2)}\n\n"
        f"CURRENT WORKFLOW JSON:\n{json.dumps(graph, indent=2)}\n\n"
        f"AVAILABLE EVIDENCE CHUNKS:\n{context_text}\n\n"
        "Return the corrected, fully evidence-grounded JSON only."
    )
    raw, model_used, err = call_gemini_text(
        system_prompt=WORKFLOW_REPAIR_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_mime_type="application/json",
        temperature=0.1,
        max_output_tokens=3000,
    )
    parsed = extract_json_object(raw)
    if parsed is None:
        return None, model_used, err or "could not parse repaired workflow JSON"
    return parsed, model_used, None


def modify_cached_graph(
    query: str,
    intent_info: dict[str, Any],
    previous_graph: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str, str | None]:
    """Modifies a cached workflow JSON graph for simplify/expand/filter follow-ups."""
    context_text = format_evidence_context(chunks)
    user_prompt = (
        f"FOLLOW-UP REQUEST: {query}\n"
        f"ACTION: {intent_info.get('followup_action', 'simplify')}\n"
        f"TARGET: {intent_info.get('target', '')}\n\n"
        f"PREVIOUS VALIDATED WORKFLOW JSON:\n{json.dumps(previous_graph, indent=2)}\n\n"
        f"AVAILABLE EVIDENCE CHUNKS:\n{context_text}\n\n"
        "Return the updated, evidence-grounded workflow JSON only."
    )
    raw, model_used, err = call_gemini_text(
        system_prompt=WORKFLOW_FOLLOWUP_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_mime_type="application/json",
        temperature=0.1,
        max_output_tokens=3000,
    )
    parsed = extract_json_object(raw)
    if parsed is None:
        return None, model_used, err or "could not parse updated workflow JSON"
    return parsed, model_used, None
