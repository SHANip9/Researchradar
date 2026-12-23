"""
core/agents/workflow/renderer.py — Interactive Streamlit Workflow Card Renderer.

Displays validated workflow payloads with:
  - Header metadata (paper, intent type, component/edge counts, validation state)
  - Four tabs: Overview | Detailed | Evidence | JSON
  - Safe Mermaid.js rendering (html.escape + securityLevel: 'strict') with
    client-side SVG, PNG, and Fullscreen buttons
  - Native .mmd and .json download buttons
  - Collapsible objective, component breakdown, supporting evidence, missing
    details, figure-reference notices, and reported experimental tables
"""

import html
import json
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from core.infra.security import sanitize_html


def render_mermaid_interactive(mermaid_code: str, diagram_id: str, height: int = 440) -> None:
    """Renders an escaped Mermaid diagram with SVG, PNG, and Fullscreen actions."""
    clean_code = (mermaid_code or "").strip().replace("`", "")
    escaped_code = html.escape(clean_code)
    safe_id = "".join(ch for ch in diagram_id if ch.isalnum() or ch in ("-", "_")) or "wf0"

    html_doc = f"""
    <div id="wrap-{safe_id}" style="background:#0d1117; border:1px solid #30363d; border-radius:8px; padding:12px; font-family:system-ui,-apple-system,sans-serif;">
        <div style="display:flex; justify-content:flex-end; gap:8px; margin-bottom:8px;">
            <button id="svg-{safe_id}" style="background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">Download SVG</button>
            <button id="png-{safe_id}" style="background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">Download PNG</button>
            <button id="fs-{safe_id}" style="background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">Fullscreen</button>
        </div>
        <div id="stage-{safe_id}" style="text-align:center; overflow:auto; min-height:280px; background:#161b22; border-radius:6px; padding:12px;">
            <pre class="mermaid" id="mmd-{safe_id}" style="background:transparent; margin:0;">{escaped_code}</pre>
        </div>
    </div>
    <script type="module">
        import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
        mermaid.initialize({{ startOnLoad: true, theme: 'default', securityLevel: 'strict' }});

        const getSvg = () => document.querySelector('#stage-{safe_id} svg');

        document.getElementById('svg-{safe_id}').addEventListener('click', () => {{
            const svg = getSvg();
            if (!svg) return;
            const data = new XMLSerializer().serializeToString(svg);
            const blob = new Blob([data], {{ type: 'image/svg+xml;charset=utf-8' }});
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = '{safe_id}.svg';
            a.click();
            URL.revokeObjectURL(url);
        }});

        document.getElementById('png-{safe_id}').addEventListener('click', () => {{
            const svg = getSvg();
            if (!svg) return;
            const rect = svg.getBoundingClientRect();
            const scale = 2;
            const data = new XMLSerializer().serializeToString(svg);
            const svgBlob = new Blob([data], {{ type: 'image/svg+xml;charset=utf-8' }});
            const url = URL.createObjectURL(svgBlob);
            const img = new Image();
            img.onload = () => {{
                const canvas = document.createElement('canvas');
                canvas.width = Math.max(800, rect.width * scale);
                canvas.height = Math.max(400, rect.height * scale);
                const ctx = canvas.getContext('2d');
                ctx.fillStyle = '#161b22';
                ctx.fillRect(0, 0, canvas.width, canvas.height);
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                URL.revokeObjectURL(url);
                const a = document.createElement('a');
                a.href = canvas.toDataURL('image/png');
                a.download = '{safe_id}.png';
                a.click();
            }};
            img.src = url;
        }});

        document.getElementById('fs-{safe_id}').addEventListener('click', () => {{
            const wrap = document.getElementById('wrap-{safe_id}');
            if (wrap.requestFullscreen) wrap.requestFullscreen();
        }});
    </script>
    """
    components.html(html_doc, height=height, scrolling=True)


def render_workflow_card(
    workflow_data: dict[str, Any],
    key_prefix: str = "wf",
    on_select_evidence=None,
) -> None:
    """Renders the full structured Workflow Intelligence panel inside chat."""
    graph = workflow_data.get("workflow", {})
    paper_id = sanitize_html(workflow_data.get("paper_id", "Paper"))
    paper_title = sanitize_html(workflow_data.get("paper_title", paper_id))
    intent_label = sanitize_html(workflow_data.get("intent_label", "Workflow"))
    validation = workflow_data.get("validation", {})
    topology = workflow_data.get("topology", {})
    mermaid_overview = workflow_data.get("mermaid_overview", "")
    mermaid_detailed = workflow_data.get("mermaid_detailed", "")
    chunks = workflow_data.get("chunks", [])
    figure_refs = workflow_data.get("figure_references", [])

    n_nodes = topology.get("node_count", len(graph.get("nodes", [])))
    n_edges = topology.get("edge_count", len(graph.get("edges", [])))
    val_status = "Validated" if validation.get("valid") else "Partially validated"
    val_color = "#2ea043" if validation.get("valid") else "#d29922"
    repairs = validation.get("repair_attempts", 0)
    pruned_note = " | Unsupported items omitted" if validation.get("pruned_unsupported") else ""

    st.markdown(
        f"""
        <div class="panel-card" style="border-left: 3px solid #8b5cf6; margin-bottom: 10px;">
            <div style="font-size: 0.72rem; color: #8b949e; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;">
                Workflow Intelligence
            </div>
            <div style="font-size: 1.05rem; font-weight: 700; color: #f0f6fc; margin: 2px 0;">
                {sanitize_html(graph.get("model_name", "Proposed Method"))} — {intent_label}
            </div>
            <div style="font-size: 0.82rem; color: #8b949e;">
                Paper: <strong style="color:#c9d1d9;">{paper_title}</strong> ·
                Components: <strong style="color:#c9d1d9;">{n_nodes}</strong> ·
                Edges: <strong style="color:#c9d1d9;">{n_edges}</strong> ·
                Subqueries: <strong style="color:#c9d1d9;">{workflow_data.get("subqueries_count", 0)}</strong> ·
                Status: <strong style="color:{val_color};">{val_status}</strong>
                (repairs: {repairs}{pruned_note})
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t_over, t_det, t_ev, t_json = st.tabs(["Overview", "Detailed", "Evidence", "JSON"])

    with t_over:
        render_mermaid_interactive(mermaid_overview, diagram_id=f"{key_prefix}_ov", height=420)
        with st.expander("View overview Mermaid source"):
            st.code(mermaid_overview, language="mermaid")

    with t_det:
        render_mermaid_interactive(mermaid_detailed, diagram_id=f"{key_prefix}_det", height=480)
        with st.expander("View detailed Mermaid source"):
            st.code(mermaid_detailed, language="mermaid")

    with t_ev:
        ev_rows = [
            {
                "ID": c.get("evidence_id", ""),
                "Page": c.get("page", 1),
                "Section": c.get("section", "General"),
                "Final Score": f"{c.get('score_final', 0.0):.3f}" if c.get("score_final") is not None else "N/A",
                "SubQ Hits": c.get("subquery_hits", 0),
                "Excerpt": " ".join(c.get("text", "").split())[:180],
            }
            for c in chunks
        ]
        if ev_rows:
            st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No evidence chunks attached.")

    with t_json:
        json_text = json.dumps(graph, indent=2)
        st.code(json_text, language="json")

    # Download buttons
    json_str = json.dumps(graph, indent=2)
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Mermaid (.mmd)",
            data=mermaid_detailed,
            file_name=f"{key_prefix}_workflow.mmd",
            mime="text/plain",
            key=f"dl_mmd_{key_prefix}",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download Workflow JSON (.json)",
            data=json_str,
            file_name=f"{key_prefix}_workflow.json",
            mime="application/json",
            key=f"dl_json_{key_prefix}",
            use_container_width=True,
        )

    # Structured expandable details
    if graph.get("objective"):
        with st.expander("Research Objective", expanded=False):
            st.write(graph["objective"])

    if graph.get("nodes"):
        if on_select_evidence is not None:
            st.caption("Inspect node source passage in the Evidence panel:")
            ev_map = {str(c.get("evidence_id", "")).upper(): c for c in chunks if c.get("evidence_id")}
            node_list = graph["nodes"]
            cols = st.columns(min(4, len(node_list)))
            for n_idx, node in enumerate(node_list):
                nid = node.get("id", f"N{n_idx + 1}")
                nlabel = f"{nid}: {str(node.get('name', ''))[:16]}"
                with cols[n_idx % len(cols)]:
                    if st.button(nlabel, key=f"node_btn_{key_prefix}_{nid}", use_container_width=True):
                        ev_ids = [str(e).upper() for e in node.get("evidence", [])]
                        matched_chunk = next((ev_map[eid] for eid in ev_ids if eid in ev_map), None)
                        if matched_chunk:
                            on_select_evidence({
                                "title": f"Node {nid} — {node.get('name', '')}",
                                "paper": matched_chunk.get("paper_title", matched_chunk.get("paper_name", "")),
                                "page": matched_chunk.get("page", 1),
                                "section": matched_chunk.get("section", "General"),
                                "sources": matched_chunk.get("sources", []),
                                "score_label": f"Final: {matched_chunk.get('score_final', 0.0):.3f}" if matched_chunk.get("score_final") is not None else "",
                                "status": f"Supported by {', '.join(ev_ids)}" if ev_ids else "Unverified",
                                "text": matched_chunk.get("text", ""),
                            })

        with st.expander("Component-wise Explanation", expanded=False):
            node_rows = [
                {
                    "ID": n.get("id", ""),
                    "Component": n.get("name", ""),
                    "Type": n.get("type", ""),
                    "Description": n.get("description", ""),
                    "Evidence": ", ".join(n.get("evidence", [])),
                }
                for n in graph["nodes"]
            ]
            st.dataframe(pd.DataFrame(node_rows), use_container_width=True, hide_index=True)

    missing = graph.get("missing_information", [])
    if missing or figure_refs:
        with st.expander("Missing Architectural Details & Figure Notices", expanded=False):
            if figure_refs:
                st.caption(
                    f"Referenced figures detected in text: {', '.join(figure_refs)}. "
                    "Text-only PDF extraction cannot inspect embedded diagrams directly."
                )
            for m in missing:
                st.write(f"- {m}")

    exp_results = graph.get("experimental_results", [])
    if exp_results:
        with st.expander("Experimental Results (Reported in Paper)", expanded=False):
            res_rows = [
                {
                    "Variant": r.get("variant", ""),
                    "Metric": r.get("metric", ""),
                    "Value": r.get("value", ""),
                    "Notes": r.get("notes", ""),
                    "Evidence": ", ".join(r.get("evidence", [])),
                }
                for r in exp_results
            ]
            st.dataframe(pd.DataFrame(res_rows), use_container_width=True, hide_index=True)

    warnings = validation.get("warnings", [])
    if warnings:
        with st.expander("Graph Validation Notes", expanded=False):
            for w in warnings:
                st.caption(f"- {w}")
