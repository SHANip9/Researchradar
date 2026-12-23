"""
core/agents/workflow/agent.py — Multi-Stage Evidence-Grounded Workflow Agent.

Orchestrates all seven stages:
  1. Intent Classification (LLM JSON mode + heuristic fallback)
  2. Smart Multi-Query Planning
  3. Section-Aware Hybrid Retrieval + Neighbor Context Expansion
  4. Structured JSON Extraction (or cached graph follow-up modification)
  5. Directed Knowledge Graph Building
  6. Evidence & Graph Validation with bounded self-correction loop (max 2 retries)
  7. Deterministic JSON -> Mermaid.js Generation (Overview + Detailed)
"""

from typing import Any

from core.agents.workflow.context_builder import (
    build_workflow_context,
    detect_figure_references,
    merge_additional_evidence,
)
from core.agents.workflow.evidence_verifier import build_context_index, resolve_citations
from core.agents.workflow.graph_builder import analyze_topology, normalize_graph
from core.agents.workflow.graph_validator import prune_unsupported, validate_graph
from core.agents.workflow.information_extractor import (
    extract_structured_graph,
    modify_cached_graph,
    repair_structured_graph,
)
from core.agents.workflow.intent_classifier import classify_intent
from core.agents.workflow.mermaid_generator import build_overview_graph, generate_mermaid
from core.agents.workflow.query_planner import generate_subqueries
from core.agents.workflow.schemas import INTENT_DISPLAY_LABELS
from core.infra.logger import get_logger
from core.rag.llm_handler import _format_offline_fallback

log = get_logger("workflow.agent")

_MAX_REPAIR_RETRIES = 2


class WorkflowAgent:
    """Multi-stage evidence-grounded /workflow intelligence agent."""

    @staticmethod
    def _build_markdown_summary(
        workflow_graph: dict[str, Any],
        intent_info: dict[str, Any],
        citations: list[dict[str, Any]],
        figure_refs: list[str],
    ) -> str:
        """Builds clean grounded markdown commentary (Mermaid rendered separately in UI)."""
        intent_label = INTENT_DISPLAY_LABELS.get(intent_info.get("intent", "METHODOLOGY"), "Workflow")
        lines = [
            f"### {workflow_graph.get('model_name', 'Proposed Method')} — {intent_label}",
        ]
        if workflow_graph.get("objective"):
            lines.append(f"**Objective:** {workflow_graph['objective']}")

        nodes = workflow_graph.get("nodes", [])
        if nodes:
            lines.append("\n#### Components")
            for n in nodes:
                ev_str = ", ".join(n.get("evidence", [])) or "N/A"
                desc = f" — {n['description']}" if n.get("description") else ""
                lines.append(f"- **{n['id']} · {n['name']}** (`{n['type']}`){desc} *(Evidence: {ev_str})*")

        results = workflow_graph.get("experimental_results", [])
        if results:
            lines.append("\n#### Experimental Results (Reported in Text)")
            lines.append("| Variant | Metric | Value | Notes | Evidence |")
            lines.append("| :--- | :--- | :--- | :--- | :--- |")
            for r in results:
                ev = ", ".join(r.get("evidence", []))
                lines.append(f"| {r['variant']} | {r['metric']} | {r['value']} | {r['notes']} | {ev} |")

        if figure_refs:
            lines.append(
                f"\n*Note: Retrieved passages reference {', '.join(figure_refs)}. "
                "Text-only PDF extraction cannot read diagrams embedded solely as images.*"
            )

        missing = workflow_graph.get("missing_information", [])
        if missing:
            lines.append("\n#### Missing / Unverified Details")
            for m in missing:
                lines.append(f"- {m}")

        return "\n".join(lines)

    @staticmethod
    def _explain_cached_node(
        node_id: str,
        cached_payload: dict[str, Any],
        intent_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Answers '/workflow explain node N4' directly from the cached validated graph."""
        graph = cached_payload.get("workflow", {})
        chunks = cached_payload.get("chunks", [])
        context_index = build_context_index(chunks)
        target = next((n for n in graph.get("nodes", []) if n["id"].upper() == node_id.upper()), None)
        if not target:
            return {
                "content": f"Node `{node_id}` was not found in the cached workflow for **{cached_payload.get('paper_id', '')}**.",
                "citations": cached_payload.get("citations", []),
                "chunks": chunks,
                "is_fallback": False,
                "model": "cached-workflow",
                "workflow_data": cached_payload,
            }

        incoming = [e for e in graph.get("edges", []) if e["target"] == target["id"]]
        outgoing = [e for e in graph.get("edges", []) if e["source"] == target["id"]]
        lines = [
            f"### Node `{target['id']}`: {target['name']} (`{target['type']}`)",
            target.get("description") or "No additional description recorded.",
        ]
        if incoming:
            lines.append("\n**Inputs / Upstream:** " + ", ".join(f"`{e['source']}` ({e['relation']})" for e in incoming))
        if outgoing:
            lines.append("**Outputs / Downstream:** " + ", ".join(f"`{e['target']}` ({e['relation']})" for e in outgoing))

        lines.append("\n**Supporting Evidence:**")
        for ev_id in target.get("evidence", []):
            c = context_index.get(ev_id.upper())
            if c:
                snip = " ".join(c.get("text", "").split())[:260]
                lines.append(f"- `{ev_id}` ({c.get('paper_title', '')}, p. {c.get('page', 1)}, {c.get('section', '')}): \"{snip}...\"")

        return {
            "content": "\n".join(lines),
            "citations": resolve_citations({"nodes": [target], "edges": incoming + outgoing}, context_index),
            "chunks": chunks,
            "is_fallback": False,
            "model": cached_payload.get("model", "cached-workflow"),
            "workflow_data": cached_payload,
        }

    @classmethod
    def run(
        cls,
        query: str,
        paper_id: str | None,
        papers_in_db: list[str] | None = None,
        cached_workflow: dict[str, Any] | None = None,
        conversation_history: str = "",
        progress_callback=None,
    ) -> dict[str, Any]:
        """Executes the multi-stage evidence-grounded /workflow pipeline."""
        def _report(msg: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(msg)
                except Exception:
                    pass

        clean_query = (query or "").strip() or "Generate the overall research methodology"
        available = papers_in_db or []

        # Guard: if multiple papers are indexed and none is uniquely selected, ask user to select one
        if not paper_id:
            if len(available) == 1:
                paper_id = available[0]
            elif len(available) > 1:
                choices = ", ".join(f"`{p}`" for p in available)
                return {
                    "content": (
                        "Please select a single research paper in **Search scope** (or mention its name "
                        f"in your `/workflow` command) so components from different papers are not mixed.\n\n"
                        f"Indexed papers: {choices}"
                    ),
                    "citations": [],
                    "chunks": [],
                    "is_fallback": False,
                    "model": "workflow-router",
                }
            else:
                return {
                    "content": "No research papers are indexed yet. Upload a PDF first.",
                    "citations": [],
                    "chunks": [],
                    "is_fallback": False,
                    "model": "workflow-router",
                }

        has_cache = bool(cached_workflow and cached_workflow.get("paper_id") == paper_id and cached_workflow.get("workflow"))

        # Stage 2: Intent Classification
        _report("Classifying workflow intent...")
        intent_info = classify_intent(clean_query, has_cached_workflow=has_cache)
        action = intent_info.get("followup_action", "none")

        # Fast-path: explain a specific node from cached validated graph
        if action == "explain_node" and has_cache and cached_workflow is not None:
            return cls._explain_cached_node(intent_info.get("target_node_id", ""), cached_workflow, intent_info)

        # Stage 3 & 4: Query Planning + Section-Aware Hybrid Retrieval
        _report("Planning targeted subqueries and retrieving evidence...")
        subqueries = generate_subqueries(clean_query, intent_info)
        chunks = build_workflow_context(clean_query, intent_info, subqueries, paper_id=paper_id, per_query_k=5)
        if not chunks:
            return {
                "content": f"No relevant passages were found in **{paper_id}** to construct this workflow.",
                "citations": [],
                "chunks": [],
                "is_fallback": True,
                "model": "Offline Fallback (no evidence)",
            }

        figure_refs = detect_figure_references(chunks)

        # Stage 5: Structured JSON Extraction (or Follow-up Graph Edit)
        _report("Extracting structured workflow JSON...")
        if action in {"simplify", "expand", "filter_stage"} and has_cache and cached_workflow is not None:
            # Merge previously verified evidence chunks with newly retrieved chunks
            existing_chunks = list(cached_workflow.get("chunks", []))
            seen_ids = {c.get("id") for c in existing_chunks}
            merged_chunks = existing_chunks[:]
            next_idx = len(merged_chunks) + 1
            for c in chunks:
                if c.get("id") not in seen_ids:
                    c_copy = dict(c)
                    c_copy["evidence_id"] = f"C{next_idx}"
                    next_idx += 1
                    merged_chunks.append(c_copy)
                    seen_ids.add(c.get("id"))
            chunks = merged_chunks
            raw_graph, model_used, err = modify_cached_graph(
                clean_query, intent_info, cached_workflow["workflow"], chunks
            )
        else:
            raw_graph, model_used, err = extract_structured_graph(
                clean_query, intent_info, paper_id, chunks
            )

        # Honest offline fallback when Gemini API is unavailable (zero fabricated graphs!)
        if raw_graph is None:
            reason = err or "Gemini API unavailable"
            fallback_text = _format_offline_fallback(clean_query, chunks, reason)
            citations = resolve_citations(
                {"nodes": [{"evidence": [c["evidence_id"] for c in chunks]}]},
                build_context_index(chunks),
            )
            return {
                "content": fallback_text,
                "citations": citations,
                "chunks": chunks,
                "is_fallback": True,
                "model": "Offline Fallback (retrieved passages only)",
            }

        # Stage 6: Graph Building + Evidence & Graph Validation + Bounded Self-Correction (<=2 retries)
        _report("Validating graph structure and evidence links...")
        graph = normalize_graph(raw_graph, default_workflow_type=intent_info.get("intent", "METHODOLOGY"))
        report = validate_graph(graph, chunks, paper_id, intent_info)
        repair_attempts = 0

        for attempt in range(_MAX_REPAIR_RETRIES):
            if report["valid"]:
                break
            repair_attempts += 1
            _report(f"Repairing unsupported items (attempt {attempt + 1}/{_MAX_REPAIR_RETRIES})...")
            log.info("Workflow validation found %d issue(s); repair attempt %d/%d", len(report["issues"]), attempt + 1, _MAX_REPAIR_RETRIES)
            chunks = merge_additional_evidence(chunks, report["issues"], paper_id, intent_info)
            repaired_raw, repaired_model, r_err = repair_structured_graph(
                graph, report["issues"], chunks, intent_info
            )
            if repaired_raw is None:
                log.warning("Workflow repair attempt %d failed: %s", attempt + 1, r_err)
                break
            model_used = repaired_model or model_used
            graph = normalize_graph(repaired_raw, default_workflow_type=intent_info.get("intent", "METHODOLOGY"))
            report = validate_graph(graph, chunks, paper_id, intent_info)

        # Safely prune any remaining ungrounded nodes/edges rather than hallucinating
        was_pruned = False
        if not report["valid"]:
            graph = prune_unsupported(graph, chunks, paper_id)
            report = validate_graph(graph, chunks, paper_id, intent_info)
            was_pruned = True

        _report("Rendering Mermaid diagram...")

        topology = analyze_topology(graph)
        context_index = build_context_index(chunks)
        citations = resolve_citations(graph, context_index)

        # Stage 7: Deterministic Python -> Mermaid.js Generation (no extra LLM call)
        mermaid_detailed = generate_mermaid(graph, direction="TD", include_edge_labels=True)
        overview_graph = build_overview_graph(graph, max_nodes=7)
        mermaid_overview = generate_mermaid(overview_graph, direction="TD", include_edge_labels=False)

        workflow_payload: dict[str, Any] = {
            "status": "success" if graph.get("nodes") else "insufficient_evidence",
            "paper_id": paper_id,
            "paper_title": chunks[0].get("paper_title", paper_id),
            "intent": intent_info,
            "intent_label": INTENT_DISPLAY_LABELS.get(intent_info.get("intent", "METHODOLOGY"), "Workflow"),
            "workflow": graph,
            "mermaid_overview": mermaid_overview,
            "mermaid_detailed": mermaid_detailed,
            "validation": {
                "valid": report["valid"],
                "warnings": report.get("warnings", []),
                "issues": report.get("issues", []),
                "repair_attempts": repair_attempts,
                "pruned_unsupported": was_pruned,
            },
            "topology": topology,
            "subqueries_count": len(subqueries),
            "evidence_chunks_count": len(chunks),
            "figure_references": figure_refs,
            "citations": citations,
            "chunks": chunks,
            "model": model_used,
        }

        summary_md = cls._build_markdown_summary(graph, intent_info, citations, figure_refs)
        return {
            "content": summary_md,
            "citations": citations,
            "chunks": chunks,
            "is_fallback": False,
            "model": model_used,
            "workflow_data": workflow_payload,
        }
