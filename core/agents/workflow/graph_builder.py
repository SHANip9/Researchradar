"""
core/agents/workflow/graph_builder.py — Stage 6: Directed Knowledge Graph Builder.

Normalizes raw extracted JSON into a clean directed graph G = (V, E), merges
duplicate node descriptions, preserves parallel branches, skip/residual edges,
and feedback/recurrent loops, and computes structural graph statistics.
"""

import re
from collections import defaultdict
from typing import Any

from core.agents.workflow.schemas import VALID_NODE_TYPES


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


def _normalize_evidence_list(raw: Any) -> list[str]:
    if not raw:
        return []
    items = [raw] if isinstance(raw, str) else list(raw)
    cleaned: list[str] = []
    for x in items:
        ev = str(x).strip().upper()
        if ev and ev not in cleaned:
            cleaned.append(ev)
    return cleaned


def normalize_graph(raw: dict[str, Any], default_workflow_type: str = "METHODOLOGY") -> dict[str, Any]:
    """Normalizes raw extraction JSON and merges duplicate nodes cleanly."""
    raw_nodes = raw.get("nodes") if isinstance(raw.get("nodes"), list) else []
    raw_edges = raw.get("edges") if isinstance(raw.get("edges"), list) else []

    nodes: list[dict[str, Any]] = []
    id_remap: dict[str, str] = {}
    name_to_id: dict[str, str] = {}

    for idx, n in enumerate(raw_nodes, start=1):
        if not isinstance(n, dict):
            continue
        orig_id = str(n.get("id") or f"N{idx}").strip()
        name = str(n.get("name") or "").strip()
        if not name:
            continue
        ntype = str(n.get("type") or "processing").strip().lower()
        if ntype not in VALID_NODE_TYPES:
            ntype = "processing"
        desc = str(n.get("description") or "").strip()
        evidence = _normalize_evidence_list(n.get("evidence"))

        key = _norm_key(name)
        if key in name_to_id:
            existing_id = name_to_id[key]
            id_remap[orig_id] = existing_id
            for existing in nodes:
                if existing["id"] == existing_id:
                    for ev in evidence:
                        if ev not in existing["evidence"]:
                            existing["evidence"].append(ev)
                    if desc and not existing["description"]:
                        existing["description"] = desc
                    break
            continue

        canonical_id = orig_id if orig_id and orig_id not in id_remap.values() else f"N{len(nodes) + 1}"
        id_remap[orig_id] = canonical_id
        name_to_id[key] = canonical_id
        nodes.append({
            "id": canonical_id,
            "name": name,
            "type": ntype,
            "description": desc,
            "evidence": evidence,
        })

    # Deduplicate edges and remap duplicate node IDs
    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for e in raw_edges:
        if not isinstance(e, dict):
            continue
        src_orig = str(e.get("source") or "").strip()
        tgt_orig = str(e.get("target") or "").strip()
        src = id_remap.get(src_orig, src_orig)
        tgt = id_remap.get(tgt_orig, tgt_orig)
        relation = str(e.get("relation") or "flows to").strip()
        evidence = _normalize_evidence_list(e.get("evidence"))
        if not src or not tgt or src == tgt:
            continue
        sig = (src, tgt, relation.lower())
        if sig in seen_edges:
            continue
        seen_edges.add(sig)
        edges.append({
            "source": src,
            "target": tgt,
            "relation": relation,
            "evidence": evidence,
        })

    exp_results = raw.get("experimental_results") if isinstance(raw.get("experimental_results"), list) else []
    cleaned_results = []
    for r in exp_results:
        if isinstance(r, dict) and (r.get("variant") or r.get("metric") or r.get("value")):
            cleaned_results.append({
                "variant": str(r.get("variant") or "").strip(),
                "metric": str(r.get("metric") or "").strip(),
                "value": str(r.get("value") or "").strip(),
                "notes": str(r.get("notes") or "").strip(),
                "evidence": _normalize_evidence_list(r.get("evidence")),
            })

    limitations = [str(x).strip() for x in (raw.get("limitations") or []) if str(x).strip()]
    missing = [str(x).strip() for x in (raw.get("missing_information") or []) if str(x).strip()]

    return {
        "model_name": str(raw.get("model_name") or "Proposed Method").strip(),
        "workflow_type": str(raw.get("workflow_type") or default_workflow_type).strip().upper(),
        "objective": str(raw.get("objective") or "").strip(),
        "nodes": nodes,
        "edges": edges,
        "experimental_results": cleaned_results,
        "limitations": limitations,
        "missing_information": missing,
    }


def analyze_topology(graph: dict[str, Any]) -> dict[str, Any]:
    """Detects parallel branches, skip connections, cycles, and disconnected components."""
    node_ids = [n["id"] for n in graph.get("nodes", [])]
    node_set = set(node_ids)
    out_adj: dict[str, list[str]] = defaultdict(list)
    undir_adj: dict[str, set[str]] = defaultdict(set)

    for e in graph.get("edges", []):
        s, t = e.get("source"), e.get("target")
        if s in node_set and t in node_set:
            out_adj[s].append(t)
            undir_adj[s].add(t)
            undir_adj[t].add(s)

    parallel_sources = [nid for nid, targets in out_adj.items() if len(targets) > 1]

    # Cycle detection via DFS color marking
    color: dict[str, int] = {nid: 0 for nid in node_ids}
    has_cycle = False

    def _dfs(u: str) -> None:
        nonlocal has_cycle
        color[u] = 1
        for v in out_adj.get(u, []):
            if color[v] == 1:
                has_cycle = True
            elif color[v] == 0:
                _dfs(v)
        color[u] = 2

    for nid in node_ids:
        if color[nid] == 0:
            _dfs(nid)

    # Connected components (undirected)
    visited: set[str] = set()
    components: list[list[str]] = []
    for nid in node_ids:
        if nid in visited:
            continue
        comp: list[str] = []
        stack = [nid]
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            comp.append(curr)
            stack.extend(undir_adj.get(curr, set()) - visited)
        components.append(comp)

    return {
        "node_count": len(node_ids),
        "edge_count": len(graph.get("edges", [])),
        "has_parallel_branches": bool(parallel_sources),
        "parallel_sources": parallel_sources,
        "has_cycle": has_cycle,
        "component_count": len(components),
        "disconnected_components": components if len(components) > 1 else [],
    }
