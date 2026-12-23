"""
core/agents/workflow/renderer.py — Focused Workflow Card Renderer.

Shows only the workflow diagram cleanly by default:
  - Compact 1-line header (model/method name, intent, validation status)
  - Four focused tabs: Overview | Detailed | Evidence | JSON
  - Overview & Detailed display ONLY the interactive diagram (SVG/PNG/Fullscreen)
  - Evidence holds source chunks, full-name node buttons (linked to Evidence Panel),
    objective, component table, missing/figure notices, and reported results
  - JSON holds the validated graph JSON plus .mmd / .json download buttons
"""

import html
import json
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from core.infra.security import sanitize_html
from core.theme import PALETTE


def render_mermaid_interactive(mermaid_code: str, diagram_id: str, height: int = 440) -> None:
    """Renders an escaped Mermaid diagram with SVG, PNG, and Fullscreen actions."""
    clean_code = (mermaid_code or "").strip().replace("`", "")
    escaped_code = html.escape(clean_code)
    safe_id = "".join(ch for ch in diagram_id if ch.isalnum() or ch in ("-", "_")) or "wf0"

    html_doc = f"""
    <div id="wrap-{safe_id}" style="background:{PALETTE["bg_base"]}; border:1px solid {PALETTE["border"]}; border-radius:8px; padding:12px; font-family:system-ui,-apple-system,sans-serif;">
        <div style="display:flex; justify-content:flex-end; gap:8px; margin-bottom:8px;">
            <button id="svg-{safe_id}" style="background:{PALETTE["bg_elevated"]};color:{PALETTE["text_primary"]};border:1px solid {PALETTE["border"]};border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">Download SVG</button>
            <button id="png-{safe_id}" style="background:{PALETTE["bg_elevated"]};color:{PALETTE["text_primary"]};border:1px solid {PALETTE["border"]};border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">Download PNG</button>
            <button id="fs-{safe_id}" style="background:{PALETTE["bg_elevated"]};color:{PALETTE["text_primary"]};border:1px solid {PALETTE["border"]};border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;">Fullscreen</button>
        </div>
        <div id="stage-{safe_id}" style="text-align:center; overflow:auto; min-height:280px; background:{PALETTE["bg_surface"]}; border-radius:6px; padding:12px;">
            <pre class="mermaid" id="mmd-{safe_id}" style="background:transparent; margin:0; color:{PALETTE["text_primary"]};">{escaped_code}</pre>
        </div>
    </div>
    <script type="module">
        import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
        mermaid.initialize({{
            startOnLoad: true,
            theme: 'dark',
            securityLevel: 'strict',
            themeVariables: {{
                darkMode: true,
                background: '{PALETTE["bg_surface"]}',
                primaryColor: '{PALETTE["node_process_bg"]}',
                primaryTextColor: '{PALETTE["text_primary"]}',
                primaryBorderColor: '{PALETTE["blue"]}',
                lineColor: '{PALETTE["text_muted"]}',
                edgeLabelBackground: '{PALETTE["bg_elevated"]}'
            }}
        }});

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
                ctx.fillStyle = '{PALETTE["bg_surface"]}';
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
    """Renders a clean diagram-first workflow card with details tucked into tabs."""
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
    val_color = PALETTE["green"] if validation.get("valid") else PALETTE["amber"]

    st.markdown(
        f"""
        <div class="panel-card" style="border-left: 3px solid {PALETTE["teal"]}; padding: 12px 16px; margin-bottom: 10px;">
            <div style="font-size: 1.02rem; font-weight: 700; color: {PALETTE["text_primary"]};">
                {sanitize_html(graph.get("model_name", "Proposed Method"))} — {intent_label}
            </div>
            <div style="font-size: 0.80rem; color: {PALETTE["text_muted"]}; margin-top: 2px;">
                {paper_title} · {n_nodes} nodes · {n_edges} edges ·
                <strong style="color:{val_color};">{val_status}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t_over, t_det, t_ev, t_json = st.tabs(["Overview", "Detailed", "Evidence", "JSON"])

    with t_over:
        render_mermaid_interactive(mermaid_overview, diagram_id=f"{key_prefix}_ov", height=420)

    with t_det:
        render_mermaid_interactive(mermaid_detailed, diagram_id=f"{key_prefix}_det", height=480)

    with t_ev:
        if graph.get("objective"):
            st.markdown(f"**Objective:** {graph['objective']}")

        if graph.get("nodes") and on_select_evidence is not None:
            st.caption("Click a node to view its supporting passage in the Evidence panel:")
            ev_map = {str(c.get("evidence_id", "")).upper(): c for c in chunks if c.get("evidence_id")}
            node_list = graph["nodes"]
            cols = st.columns(min(2, len(node_list)))
            for n_idx, node in enumerate(node_list):
                nid = node.get("id", f"N{n_idx + 1}")
                nlabel = f"{nid}: {str(node.get('name', 'Component'))}"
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

        if graph.get("nodes"):
            with st.expander("Component Breakdown", expanded=False):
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

        ev_rows = [
            {
                "ID": c.get("evidence_id", ""),
                "Page": c.get("page", 1),
                "Section": c.get("section", "General"),
                "Final Score": f"{c.get('score_final', 0.0):.3f}" if c.get("score_final") is not None else "N/A",
                "Excerpt": " ".join(c.get("text", "").split())[:180],
            }
            for c in chunks
        ]
        if ev_rows:
            with st.expander("Supporting Passages", expanded=False):
                st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No evidence chunks attached.")

        missing = graph.get("missing_information", [])
        if missing or figure_refs:
            with st.expander("Missing Details & Figure Notices", expanded=False):
                if figure_refs:
                    st.caption(
                        f"Referenced figures detected in text: {', '.join(figure_refs)}. "
                        "Text-only PDF extraction cannot inspect embedded diagrams directly."
                    )
                for m in missing:
                    st.write(f"- {m}")

        exp_results = graph.get("experimental_results", [])
        if exp_results:
            with st.expander("Reported Experimental Results", expanded=False):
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

    with t_json:
        json_text = json.dumps(graph, indent=2)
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
                data=json_text,
                file_name=f"{key_prefix}_workflow.json",
                mime="application/json",
                key=f"dl_json_{key_prefix}",
                use_container_width=True,
            )
        st.code(json_text, language="json")
        with st.expander("Mermaid source (.mmd)", expanded=False):
            st.code(mermaid_detailed, language="mermaid")
