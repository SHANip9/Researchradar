"""
core/agents/workflow/mermaid_generator.py — Deterministic JSON-to-Mermaid Renderer.

Converts a validated workflow JSON graph directly into styled Mermaid.js syntax
without calling an LLM. Preserves parallel branches, skip edges, decisions, and loops.
"""

import re
import unicodedata
from typing import Any

# Recommended node color scheme (dark readable text on light pastel fills)
_CLASS_DEFS: list[str] = [
    "classDef input fill:#DCFCE7,stroke:#16A34A,color:#14532D,stroke-width:1.5px",
    "classDef processing fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:1.5px",
    "classDef model fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:1.5px",
    "classDef decision fill:#FEF9C3,stroke:#CA8A04,color:#713F12,stroke-width:1.5px",
    "classDef fusion fill:#CFFAFE,stroke:#0891B2,color:#164E63,stroke-width:1.5px",
    "classDef output fill:#FFEDD5,stroke:#EA580C,color:#7C2D12,stroke-width:1.5px",
    "classDef missing fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D,stroke-width:1.5px",
]

_TYPE_TO_CLASS: dict[str, str] = {
    "input": "input",
    "problem": "missing",
    "gap": "missing",
    "processing": "processing",
    "objective": "processing",
    "model": "model",
    "solution": "model",
    "fusion": "fusion",
    "decision": "decision",
    "output": "output",
    "result": "output",
    "missing": "missing",
}


def clean_label(value: Any, max_len: int = 80) -> str:
    """Normalizes and strips characters that can break Mermaid syntax."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = re.sub(r"[^\w\s.,:+()/\-]", " ", text)
    cleaned = " ".join(text.split())[:max_len]
    return cleaned or "Unnamed"


def generate_mermaid(graph: dict[str, Any], direction: str = "TD", include_edge_labels: bool = True) -> str:
    """Generates valid Mermaid flowchart syntax from a validated workflow graph."""
    if direction not in {"TD", "LR"}:
        direction = "TD"

    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    if not nodes:
        return 'flowchart TD\n    N0["No supported components found"]'

    lines: list[str] = [f"flowchart {direction}"]
    node_ids: dict[str, str] = {}
    class_groups: dict[str, list[str]] = {}

    for index, node in enumerate(nodes):
        original_id = str(node.get("id", f"N{index}"))
        if original_id in node_ids:
            continue
        safe_id = f"N{index}"
        node_ids[original_id] = safe_id
        label = clean_label(node.get("name", "Unnamed"))
        node_type = str(node.get("type", "processing")).lower()

        if node_type in {"input", "output", "result"}:
            lines.append(f'    {safe_id}(["{label}"])')
        elif node_type == "decision":
            lines.append(f'    {safe_id}{{"{label}"}}')
        else:
            lines.append(f'    {safe_id}["{label}"]')

        cls = _TYPE_TO_CLASS.get(node_type, "processing")
        class_groups.setdefault(cls, []).append(safe_id)

    for edge in edges:
        src = node_ids.get(str(edge.get("source", "")))
        tgt = node_ids.get(str(edge.get("target", "")))
        if not src or not tgt or src == tgt:
            continue
        relation = clean_label(edge.get("relation", ""), max_len=48)
        if include_edge_labels and relation and relation.lower() != "flows to":
            lines.append(f'    {src} -->|"{relation}"| {tgt}')
        else:
            lines.append(f"    {src} --> {tgt}")

    lines.append("")
    lines.extend(f"    {cdef}" for cdef in _CLASS_DEFS)
    for cls, ids in class_groups.items():
        lines.append(f"    class {','.join(ids)} {cls}")

    return "\n".join(lines)


def build_overview_graph(graph: dict[str, Any], max_nodes: int = 7) -> dict[str, Any]:
    """Produces a compact overview subgraph for the [Overview] tab."""
    nodes = graph.get("nodes", [])
    if len(nodes) <= max_nodes:
        return graph

    priority_types = {"input", "problem", "gap", "objective", "solution", "model", "fusion", "output", "result"}
    selected: list[dict[str, Any]] = []
    # Always include first node and last node
    if nodes:
        selected.append(nodes[0])
    for n in nodes[1:-1]:
        if len(selected) >= max_nodes - 1:
            break
        if n.get("type") in priority_types or len(n.get("evidence", [])) >= 1:
            selected.append(n)
    if len(nodes) > 1:
        selected.append(nodes[-1])

    selected_ids = {n["id"] for n in selected}
    # Preserve direct edges, else chain consecutive overview nodes only if connected in original
    kept_edges = [
        e for e in graph.get("edges", [])
        if e.get("source") in selected_ids and e.get("target") in selected_ids
    ]
    if not kept_edges and len(selected) >= 2:
        for a, b in zip(selected, selected[1:]):
            kept_edges.append({"source": a["id"], "target": b["id"], "relation": "stage", "evidence": a.get("evidence", [])})

    return {
        **graph,
        "nodes": selected,
        "edges": kept_edges,
    }
