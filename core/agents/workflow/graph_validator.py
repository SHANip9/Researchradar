"""
core/agents/workflow/graph_validator.py — Stage 7: Programmatic Graph & Evidence Validator.

Checks:
  1. Schema validity (non-empty nodes list, required keys)
  2. Node evidence presence & paper ownership
  3. Edge endpoint existence & evidence presence
  4. Duplicate node detection
  5. Connectivity check (flags disconnected components)
  6. Cycle check (warns on unexpected cycles outside iterative intents)
  7. Citation membership (all evidence IDs exist in selected paper context)
  8. Completeness (flags missing input or output nodes)

Also provides ``prune_unsupported`` to safely omit ungrounded nodes/edges
instead of rendering hallucinated components.
"""

from typing import Any

from core.agents.workflow.evidence_verifier import build_context_index, verify_evidence_ids
from core.agents.workflow.graph_builder import analyze_topology
from core.agents.workflow.schemas import CYCLIC_ALLOWED_INTENTS


def validate_graph(
    graph: dict[str, Any],
    chunks: list[dict[str, Any]],
    paper_id: str,
    intent_info: dict[str, Any],
) -> dict[str, Any]:
    """Runs all programmatic validation checks on a normalized workflow graph."""
    context_index = build_context_index(chunks)
    issues: list[dict[str, Any]] = []
    warnings: list[str] = []

    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])

    if not nodes:
        issues.append({
            "kind": "schema",
            "message": "No supported workflow nodes were extracted from the paper.",
            "query_hint": "proposed methodology architecture steps overview",
        })
        return {"valid": False, "issues": issues, "warnings": warnings, "topology": {}}

    node_ids = [n["id"] for n in nodes]
    node_set = set(node_ids)
    if len(node_ids) != len(node_set):
        issues.append({"kind": "duplicate", "message": "Duplicate node IDs detected."})

    # Node & citation checks
    for n in nodes:
        valid_ev, invalid_ev = verify_evidence_ids(n.get("evidence", []), context_index, paper_id)
        if invalid_ev:
            issues.append({
                "kind": "citation",
                "message": f"Node '{n['name']}' references invalid evidence IDs: {invalid_ev}.",
                "query_hint": n["name"],
            })
        if not valid_ev:
            issues.append({
                "kind": "node_evidence",
                "message": f"Node '{n['name']}' ({n['id']}) lacks valid paper evidence.",
                "query_hint": f"{n['name']} {n.get('description', '')}",
            })

    # Edge endpoint & evidence checks
    for e in edges:
        if e.get("source") not in node_set or e.get("target") not in node_set:
            issues.append({
                "kind": "edge_endpoint",
                "message": f"Edge {e.get('source')} -> {e.get('target')} references a missing node.",
            })
            continue
        valid_ev, invalid_ev = verify_evidence_ids(e.get("evidence", []), context_index, paper_id)
        if invalid_ev:
            issues.append({
                "kind": "citation",
                "message": f"Edge {e['source']} -> {e['target']} references invalid evidence IDs: {invalid_ev}.",
                "query_hint": e.get("relation", ""),
            })
        if not valid_ev:
            issues.append({
                "kind": "edge_evidence",
                "message": f"Edge {e['source']} -> {e['target']} ('{e.get('relation', '')}') lacks valid evidence.",
                "query_hint": f"{e.get('relation', '')} connection",
            })

    # Experimental result evidence check (soft warning, stripped if ungrounded)
    for r in graph.get("experimental_results", []):
        valid_ev, _ = verify_evidence_ids(r.get("evidence", []), context_index, paper_id)
        if not valid_ev:
            warnings.append(f"Dropped unverified experimental metric: {r.get('metric', '')}")

    # Structural topology checks
    topology = analyze_topology(graph)
    if topology["component_count"] > 1 and len(nodes) > 2:
        warnings.append(f"Graph contains {topology['component_count']} disconnected components.")

    intent = intent_info.get("intent", "METHODOLOGY")
    if topology["has_cycle"] and intent not in CYCLIC_ALLOWED_INTENTS:
        warnings.append("Graph contains a cycle; verify whether feedback loop is explicitly stated in the paper.")

    # Completeness checks (warnings unless graph is too sparse)
    types = {n.get("type") for n in nodes}
    if intent == "RESEARCH_MOTIVATION":
        if not (types & {"problem", "gap", "input"}):
            warnings.append("Research motivation graph has no explicit problem or gap node.")
        if not (types & {"objective", "solution", "result", "output"}):
            warnings.append("Research motivation graph has no explicit objective, solution, or outcome node.")
    else:
        if "input" not in types and "problem" not in types:
            warnings.append("Workflow graph has no explicit input node.")
        if "output" not in types and "result" not in types:
            warnings.append("Workflow graph has no explicit output node.")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "topology": topology,
    }


def prune_unsupported(
    graph: dict[str, Any],
    chunks: list[dict[str, Any]],
    paper_id: str,
) -> dict[str, Any]:
    """Safely removes any nodes, edges, or metrics lacking valid selected-paper evidence."""
    context_index = build_context_index(chunks)
    missing = list(graph.get("missing_information", []))

    kept_nodes: list[dict[str, Any]] = []
    kept_ids: set[str] = set()
    for n in graph.get("nodes", []):
        valid_ev, _ = verify_evidence_ids(n.get("evidence", []), context_index, paper_id)
        if valid_ev:
            n_copy = dict(n)
            n_copy["evidence"] = valid_ev
            kept_nodes.append(n_copy)
            kept_ids.add(n_copy["id"])
        else:
            missing.append(f"Omitted unsupported component: {n.get('name', n.get('id'))}")

    kept_edges: list[dict[str, Any]] = []
    for e in graph.get("edges", []):
        if e.get("source") not in kept_ids or e.get("target") not in kept_ids:
            continue
        valid_ev, _ = verify_evidence_ids(e.get("evidence", []), context_index, paper_id)
        if valid_ev:
            e_copy = dict(e)
            e_copy["evidence"] = valid_ev
            kept_edges.append(e_copy)
        else:
            missing.append(f"Omitted unsupported edge: {e.get('source')} -> {e.get('target')}")

    kept_results: list[dict[str, Any]] = []
    for r in graph.get("experimental_results", []):
        valid_ev, _ = verify_evidence_ids(r.get("evidence", []), context_index, paper_id)
        if valid_ev:
            r_copy = dict(r)
            r_copy["evidence"] = valid_ev
            kept_results.append(r_copy)

    pruned = dict(graph)
    pruned["nodes"] = kept_nodes
    pruned["edges"] = kept_edges
    pruned["experimental_results"] = kept_results
    pruned["missing_information"] = list(dict.fromkeys(missing))
    return pruned
