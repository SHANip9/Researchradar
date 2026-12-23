"""
app.py — ResearchRadar Streamlit Application.

Three main tabs:
  1. Research Chat: Hybrid RAG Q&A and slash-command agents
     (/debate, /compare, /workflow, /summarize, /predict).
  2. Paper Analysis:
     - Paper Profile (heuristic tone, section volume, trajectory, rigor counts,
       concepts, optional multi-paper comparison matrix and similarity heatmap).
     - Answer Evaluation (RAGAS-style proxy metrics across the session).
  3. System Health: Operation counts, error rate, uptime, and latency table.
"""

import html
import os
import re
import tempfile

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from core.evaluation.analytics import (
    analyze_inquiry_semantic_alignment,
    analyze_paper_bias,
    compute_corpus_comparison,
    compute_paper_stance,
    compute_paper_trajectory,
    compute_similarity_matrix,
    extract_paper_section_breakdown,
    extract_top_concepts,
)
from core.config import MAX_PDF_PAGES, MAX_PDF_SIZE_MB, has_gemini_api_key
from core.engine import (
    clear_database,
    delete_paper,
    get_all_chunks,
    get_indexed_papers,
    ingest_paper,
)
from core.infra.logger import get_logger
from core.infra.metrics import metrics
from core.agents.query_router import parse_and_route_query
from core.agents.workflow.renderer import render_workflow_card
from core.evaluation.ragas_eval import ragas_tracker
from core.infra.security import (
    ValidationError,
    sanitize_filename,
    sanitize_html,
    sanitize_user_input,
    validate_pdf_upload,
)
from core.ui import inject_clean_css
from memory.conversation import ConversationMemory
from memory.workflow_cache import WorkflowCache

log = get_logger("app")


def _upload_key(uploaded_file) -> str:
    """Returns a unique key for a Streamlit UploadedFile instance."""
    fid = getattr(uploaded_file, "file_id", None)
    if fid:
        return str(fid)
    return f"{sanitize_filename(uploaded_file.name)}:{getattr(uploaded_file, 'size', 0)}"


def render_content_with_visual_mermaid(text: str) -> None:
    """Renders assistant markdown with raw HTML disabled and Mermaid blocks escaped."""
    mermaid_blocks = re.findall(r"```mermaid\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r"```mermaid\s*.*?\s*```", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    if clean_text:
        st.markdown(clean_text, unsafe_allow_html=False)
    elif not mermaid_blocks:
        st.markdown(text, unsafe_allow_html=False)

    if mermaid_blocks:
        st.markdown("##### Workflow Diagram")
        for idx, code in enumerate(mermaid_blocks):
            clean_code = code.strip().replace("`", "")
            escaped_code = html.escape(clean_code)
            html_code = f"""
            <div id="mermaid-box-{idx}" style="background: #161b22; padding: 16px; border-radius: 8px; border: 1px solid #30363d; text-align: center; overflow: auto;">
                <pre class="mermaid" style="background: transparent; color: #e6edf3;">{escaped_code}</pre>
            </div>
            <script type="module">
                import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
                mermaid.initialize({{ startOnLoad: true, theme: 'dark', securityLevel: 'strict' }});
            </script>
            """
            components.html(html_code, height=380, scrolling=True)
            with st.expander("View Mermaid source"):
                st.code(clean_code, language="mermaid")


def render_citations(citations: list[dict]) -> None:
    """Renders escaped citation badges with optional cross-encoder re-rank score."""
    if not citations:
        return
    tags = []
    for cit in citations:
        paper = sanitize_html(cit.get("paper", "Paper"))
        page = sanitize_html(cit.get("page", 1))
        sec = sanitize_html(cit.get("section", "General"))
        extra = ""
        if cit.get("cross_score") is not None:
            extra = f" | Re-rank: {float(cit['cross_score']):.2f}"
        elif cit.get("rrf_score") is not None:
            extra = f" | RRF: {float(cit['rrf_score']):.4f}"
        tags.append(f'<span class="citation-tag">{paper} (p. {page}, {sec}{extra})</span>')

    st.markdown(
        '<div style="margin-top: 10px; padding-top: 8px; border-top: 1px solid #30363d;">'
        '<span style="color: #8b949e; font-size: 0.76rem; font-weight: 600; text-transform: uppercase;">'
        'Citations:</span><br>' + "".join(tags) + "</div>",
        unsafe_allow_html=True,
    )


def render_ragas_scorecard(ragas: dict | None) -> None:
    """Renders the compact RAGAS-style proxy evaluation summary and expander."""
    if not ragas:
        return

    score = ragas.get("ragas_score", 0.0)
    tier = sanitize_html(ragas.get("quality_tier", ""))
    tier_color = sanitize_html(ragas.get("tier_color", "#3b82f6"))
    faith = round(ragas.get("faithfulness", 0.0) * 100, 1)
    relev = round(ragas.get("answer_relevance", 0.0) * 100, 1)
    prec = round(ragas.get("context_precision", 0.0) * 100, 1)
    rec = round(ragas.get("context_recall", 0.0) * 100, 1)

    st.markdown(
        f"""
        <div class="eval-bar">
            <span style="font-weight: 700; color: {tier_color};">Proxy Evaluation Score: {score}/100</span>
            <span style="color: #8b949e;"> ({tier})</span>
            &nbsp;&nbsp;|&nbsp;&nbsp;
            Faithfulness (proxy): <strong>{faith}%</strong>
            &nbsp;·&nbsp; Relevance: <strong>{relev}%</strong>
            &nbsp;·&nbsp; Precision: <strong>{prec}%</strong>
            &nbsp;·&nbsp; Recall: <strong>{rec}%</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("View proxy evaluation details"):
        st.caption(
            "These are heuristic RAGAS-style proxy scores for monitoring. "
            "The cross-encoder measures relevance, not logical entailment."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Faithfulness (proxy)", f"{faith}%")
        m2.metric("Answer Relevance (proxy)", f"{relev}%")
        m3.metric("Context Precision (proxy)", f"{prec}%")
        m4.metric("Context Recall (proxy)", f"{rec}%")

        claims = ragas.get("claims_audit", [])
        if claims:
            st.markdown("##### Claim-Level Relevance Check")
            status_labels = {
                "HIGH_OVERLAP": "High overlap",
                "MODERATE_OVERLAP": "Moderate overlap",
                "LOW_OVERLAP": "Low overlap",
                "UNGROUNDED": "No context",
            }
            rows = [
                {
                    "#": idx + 1,
                    "Claim": c.get("claim", ""),
                    "Status": status_labels.get(c.get("status", ""), c.get("status", "")),
                    "Score": f"{c.get('confidence', 0.0):.2f}",
                    "Paper": str(c.get("paper", ""))[:32],
                    "Page": c.get("page", 0),
                }
                for idx, c in enumerate(claims)
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        prov = ragas.get("retrieval_provenance", {})
        if prov:
            st.caption(
                f"Retrieved chunks evaluated: {prov.get('total_chunks', 0)} · "
                f"Vector only: {prov.get('vector_only_count', 0)} · "
                f"BM25 only: {prov.get('bm25_only_count', 0)} · "
                f"Both: {prov.get('hybrid_both_count', 0)} · "
                f"Top rank source: {prov.get('top_rank_source', 'N/A')}"
            )


def render_assistant_message(msg: dict, msg_index: int = 0) -> None:
    """Renders an assistant response container consistently for history and live turns."""
    badge_class = sanitize_html(msg.get("badge_class", "agent-badge-qa"))
    agent_title = sanitize_html(msg.get("agent_title", "Grounded Research Q&A"))
    is_fallback = msg.get("is_fallback", False)
    model_name = sanitize_html(msg.get("model", ""))

    mode_badge = ""
    if is_fallback:
        mode_badge = '<span class="agent-badge mode-tag-offline">Offline Fallback</span>'
    elif model_name:
        mode_badge = f'<span class="agent-badge mode-tag-live">{model_name}</span>'

    with st.container(border=True):
        st.markdown(
            f'<span class="agent-badge {badge_class}">{agent_title}</span>{mode_badge}',
            unsafe_allow_html=True,
        )
        if msg.get("workflow_data"):
            render_workflow_card(msg["workflow_data"], key_prefix=f"wf_{msg_index}")
        else:
            render_content_with_visual_mermaid(msg.get("content", ""))
        render_citations(msg.get("citations", []))
        render_ragas_scorecard(msg.get("ragas"))


# ─── Page Setup ───────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchRadar",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_clean_css()

# ─── Session State Initialization ─────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ignored_upload_ids" not in st.session_state:
    st.session_state.ignored_upload_ids = set()
if "paper_upload_ids" not in st.session_state:
    st.session_state.paper_upload_ids = {}
if "conversation_memory" not in st.session_state:
    st.session_state.conversation_memory = ConversationMemory(max_turns=5)
if "workflow_cache" not in st.session_state:
    st.session_state.workflow_cache = WorkflowCache()


# ─── Sidebar: Document Ingestion & Management ─────────────────
with st.sidebar:
    st.markdown('<div class="brand-title">ResearchRadar</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">Hybrid RAG Research Paper Assistant</div>', unsafe_allow_html=True)
    st.divider()

    st.markdown("### Upload Papers")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Accepted format: PDF with extractable text. Limits: {MAX_PDF_SIZE_MB} MB and {MAX_PDF_PAGES} pages per file.",
    )

    if uploaded_files:
        current_papers = set(get_indexed_papers())
        new_indexed = 0
        for uploaded_file in uploaded_files:
            up_id = _upload_key(uploaded_file)
            paper_name = sanitize_filename(uploaded_file.name)
            if up_id in st.session_state.ignored_upload_ids:
                continue
            if paper_name in current_papers:
                st.session_state.paper_upload_ids.setdefault(paper_name, set()).add(up_id)
                continue

            try:
                validate_pdf_upload(uploaded_file)

                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                with st.spinner(f"Indexing {paper_name}..."):
                    try:
                        title = re.sub(r"\.pdf$", "", paper_name, flags=re.IGNORECASE).replace("_", " ").strip()
                        chunk_count = ingest_paper(
                            pdf_path=tmp_path,
                            paper_name=paper_name,
                            metadata={"title": title or paper_name},
                        )
                        st.session_state.paper_upload_ids.setdefault(paper_name, set()).add(up_id)
                        current_papers.add(paper_name)
                        st.success(f"Indexed {paper_name} ({chunk_count} chunks)")
                        new_indexed += 1
                    finally:
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
            except ValidationError as ve:
                st.session_state.ignored_upload_ids.add(up_id)
                st.error(f"Rejected {paper_name}: {ve}")
            except Exception as exc:
                st.session_state.ignored_upload_ids.add(up_id)
                log.error("Failed to ingest %s: %s", paper_name, exc)
                st.error(f"Error processing {paper_name}: {exc}")

        if new_indexed > 0:
            st.rerun()

    st.divider()

    papers_in_db = get_indexed_papers()
    st.markdown(f"### Indexed Papers ({len(papers_in_db)})")

    if not papers_in_db:
        st.info("No papers indexed yet. Upload a PDF above to begin.")
    else:
        for p in papers_in_db:
            c1, c2 = st.columns([4, 1])
            with c1:
                st.text(p)
            with c2:
                if st.button("Delete", key=f"del_{p}", help=f"Remove {p}"):
                    for uid in st.session_state.paper_upload_ids.pop(p, set()):
                        st.session_state.ignored_upload_ids.add(uid)
                    delete_paper(p)
                    st.session_state.workflow_cache.remove(p)
                    st.rerun()

        st.divider()
        if st.button("Reset and Clear All", use_container_width=True):
            clear_database()
            st.session_state.ignored_upload_ids.clear()
            st.session_state.paper_upload_ids.clear()
            st.session_state.chat_history = []
            st.session_state.conversation_memory.clear()
            st.session_state.workflow_cache.clear()
            ragas_tracker.clear()
            st.rerun()

    st.divider()
    if has_gemini_api_key():
        st.caption("Status: Gemini API key configured (retrieved passages sent to Google Gemini).")
    else:
        st.caption("Status: Offline fallback mode (no API key configured; retrieved passages only).")

    health = metrics.get_health()
    st.caption(f"Uptime: {health['uptime_seconds']}s | Ops: {health['total_requests']}")


# ─── Empty State ──────────────────────────────────────────────
if not papers_in_db:
    st.markdown(
        """
        <div class="panel-card" style="padding: 28px 24px;">
            <h2 style="margin-top: 0; color: #f0f6fc;">ResearchRadar</h2>
            <p style="color: #8b949e; max-width: 680px; line-height: 1.6;">
                Upload one or more text-based research PDFs in the sidebar to index them locally with
                all-MiniLM-L6-v2 embeddings, ChromaDB, and BM25. Search uses Reciprocal Rank Fusion
                and cross-encoder re-ranking. Retrieved passages are sent to the Google Gemini API
                when a valid key is configured; otherwise, offline mode displays retrieved passages only.
            </p>
            <div style="margin-top: 12px;">
                <span class="citation-tag"><code>/debate &lt;claim&gt;</code></span>
                <span class="citation-tag"><code>/compare &lt;A vs B&gt;</code></span>
                <span class="citation-tag"><code>/workflow &lt;aspect&gt;</code></span>
                <span class="citation-tag"><code>/summarize</code></span>
                <span class="citation-tag"><code>/predict &lt;topic&gt;</code></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ─── Main Tab Navigation ──────────────────────────────────────
tab_chat, tab_dashboard, tab_telemetry = st.tabs([
    "Research Chat",
    "Paper Analysis",
    "System Health",
])


# ═════════════════════════════════════════════════════════════
# TAB 1: Research Chat
# ═════════════════════════════════════════════════════════════
with tab_chat:
    paper_options = ["All Papers"] + papers_in_db
    c_scope, c_clear = st.columns([4, 1])
    with c_scope:
        selected_filter = st.selectbox("Search scope", paper_options, index=0, key="qa_scope")
        active_filter = None if selected_filter == "All Papers" else selected_filter
    with c_clear:
        st.write("")
        st.write("")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.conversation_memory.clear()
            st.rerun()

    chat_display_area = st.container()
    chat_prompt = st.chat_input(
        "Ask a question or use /debate, /compare, /workflow, /summarize, /predict"
    )

    with chat_display_area:
        if not st.session_state.chat_history and not chat_prompt:
            st.info(
                "Ask a question about the indexed papers, or use a command: "
                "`/debate <stance>`, `/compare <A vs B>`, `/workflow <aspect>`, "
                "`/summarize`, or `/predict <topic>`."
            )

        for idx, msg in enumerate(st.session_state.chat_history):
            if msg["role"] == "user":
                safe_user = html.escape(msg["content"])
                st.markdown(
                    f'<div class="user-msg-box"><strong>You:</strong><br>{safe_user}</div>',
                    unsafe_allow_html=True,
                )
            else:
                render_assistant_message(msg, msg_index=idx)

        if chat_prompt:
            q = sanitize_user_input(chat_prompt.strip())
            if q:
                history_prompt = st.session_state.conversation_memory.get_history_prompt()
                prev_query = st.session_state.conversation_memory.get_last_user_query()
                cached_wf = st.session_state.workflow_cache.get(active_filter)

                st.session_state.chat_history.append({"role": "user", "content": q})
                st.markdown(
                    f'<div class="user-msg-box"><strong>You:</strong><br>{html.escape(q)}</div>',
                    unsafe_allow_html=True,
                )

                with st.spinner("Retrieving passages and generating response..."):
                    routed = parse_and_route_query(
                        q,
                        active_filter,
                        papers_in_db,
                        conversation_history=history_prompt,
                        previous_query=prev_query,
                        cached_workflow=cached_wf,
                    )

                wf_data = routed.get("workflow_data")
                if wf_data and wf_data.get("paper_id") and wf_data.get("workflow"):
                    st.session_state.workflow_cache.store(wf_data["paper_id"], wf_data)

                new_msg_idx = len(st.session_state.chat_history)
                assistant_msg = {
                    "role": "assistant",
                    "agent": routed["agent"],
                    "agent_title": routed["agent_title"],
                    "badge_class": routed["badge_class"],
                    "content": routed["content"],
                    "citations": routed.get("citations", []),
                    "ragas": routed.get("ragas"),
                    "is_fallback": routed.get("is_fallback", False),
                    "model": routed.get("model", ""),
                    "workflow_data": wf_data,
                }
                render_assistant_message(assistant_msg, msg_index=new_msg_idx)
                st.session_state.chat_history.append(assistant_msg)
                st.session_state.conversation_memory.add_turn(
                    user_query=q,
                    response_content=routed["content"],
                    agent=routed["agent"],
                )


# ═════════════════════════════════════════════════════════════
# TAB 2: Paper Analysis
# ═════════════════════════════════════════════════════════════
with tab_dashboard:
    subtab_semantic, subtab_ragas = st.tabs(["Paper Profile", "Answer Evaluation"])

    with subtab_semantic:
        st.markdown("### Paper Profile and Rhetorical Analysis")
        st.caption(
            "Heuristic indicators derived from phrase counts and embeddings. "
            "Use these as aids to reading, not as expert judgements of paper quality."
        )

        col_p_sel, col_p_opt = st.columns([3, 2])
        with col_p_sel:
            selected_dash_paper = st.selectbox(
                "Select paper",
                papers_in_db,
                index=0,
                key="dash_paper_select",
            )
        with col_p_opt:
            st.write("")
            st.write("")
            show_corpus_matrix = st.checkbox(
                "Show multi-paper comparison matrix",
                value=False,
                key="chk_show_corpus_matrix",
            )

        # Fetch chunks once per selected paper
        selected_chunks = get_all_chunks(paper_name=selected_dash_paper)
        profile = analyze_paper_bias(selected_dash_paper, chunks=selected_chunks)
        stance = compute_paper_stance(selected_dash_paper, chunks=selected_chunks)
        sections = extract_paper_section_breakdown(selected_dash_paper, chunks=selected_chunks)
        concepts = extract_top_concepts(selected_dash_paper, top_n=12, chunks=selected_chunks)
        trajectory_df = compute_paper_trajectory(selected_dash_paper, max_points=35, chunks=selected_chunks)
        inquiry_data = analyze_inquiry_semantic_alignment(
            selected_dash_paper, st.session_state.chat_history, chunks=selected_chunks
        )

        dom_tone_name, dom_tone_pct = max(stance.items(), key=lambda x: x[1]) if stance else ("N/A", 0.0)
        safe_paper = sanitize_html(selected_dash_paper)
        safe_title = sanitize_html(profile.get("paper_title", selected_dash_paper))
        safe_tier = sanitize_html(profile.get("quality_tier", ""))
        safe_tier_color = sanitize_html(profile.get("quality_color", "#3b82f6"))

        st.markdown(
            f"""
            <div class="panel-card" style="border-left: 3px solid #3b82f6;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                    <div>
                        <div style="font-size: 0.74rem; color: #8b949e; font-weight: 600; text-transform: uppercase;">
                            Selected Paper
                        </div>
                        <div style="font-size: 1.15rem; font-weight: 700; color: #f0f6fc;">{safe_paper}</div>
                        <div style="font-size: 0.85rem; color: #8b949e;">
                            Title: <strong style="color: #c9d1d9;">{safe_title}</strong> ·
                            Pages: <strong style="color: #c9d1d9;">{profile.get('total_pages', 0)}</strong> ·
                            Chunks: <strong style="color: #c9d1d9;">{profile.get('total_chunks', 0):,}</strong> ·
                            Est. words: <strong style="color: #c9d1d9;">{profile.get('total_words', 0):,}</strong>
                        </div>
                    </div>
                    <span class="citation-tag" style="border-color: {safe_tier_color}; color: {safe_tier_color}; font-weight: 600;">
                        {safe_tier}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-num" style="color: {safe_tier_color};">'
                f'{profile.get("quality_score", 0)}/100</div>'
                f'<div class="metric-title">Composite Indicator</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            bias_color = sanitize_html(profile.get("bias_color", "#2ea043"))
            st.markdown(
                f'<div class="metric-card"><div class="metric-num" style="color: {bias_color};">'
                f'{profile.get("objectivity_score", 0)}/100</div>'
                f'<div class="metric-title">Objectivity Indicator</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-num" style="color: #58a6ff;">'
                f'{profile.get("empirical_rigor", 0)}/100</div>'
                f'<div class="metric-title">Rigor Indicator</div></div>',
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f'<div class="metric-card"><div class="metric-num" style="color: #d2a8ff;">'
                f'{dom_tone_pct:.0f}%</div>'
                f'<div class="metric-title">Dominant Tone: {sanitize_html(dom_tone_name.split()[0])}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        col_chart1, col_chart2 = st.columns(2)

        with col_chart1:
            st.markdown("#### Rhetorical Tone Distribution")
            st.caption("Share of chunks assigned to each heuristic tone bucket.")
            df_stance = pd.DataFrame(list(stance.items()), columns=["Tone", "Percentage"])
            fig_tone = px.pie(
                df_stance,
                values="Percentage",
                names="Tone",
                hole=0.55,
                color="Tone",
                color_discrete_map={
                    "Informative & Objective": "#3b82f6",
                    "Technical & Methodological": "#8b5cf6",
                    "Assertive / SOTA Claims": "#2ea043",
                    "Cautious & Critical": "#f85149",
                },
            )
            fig_tone.update_traces(textinfo="percent", textposition="inside")
            fig_tone.update_layout(
                annotations=[dict(
                    text=f"<b>{dom_tone_pct:.0f}%</b><br>{html.escape(dom_tone_name.split()[0])}",
                    x=0.5, y=0.5, showarrow=False, font=dict(color="#e6edf3", size=14),
                )],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#c9d1d9"),
                margin=dict(l=10, r=10, t=15, b=10),
                height=300,
                legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_tone, use_container_width=True)

        with col_chart2:
            st.markdown("#### Section Volume Breakdown")
            st.caption("Chunk count per detected section (heuristic per-page labels).")
            if sections:
                df_sections = pd.DataFrame(list(sections.items()), columns=["Section", "Chunks"])
                fig_sections = px.bar(
                    df_sections,
                    x="Chunks",
                    y="Section",
                    orientation="h",
                    color="Chunks",
                    color_continuous_scale=[[0, "#1d4ed8"], [1.0, "#60a5fa"]],
                )
                fig_sections.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#c9d1d9"),
                    margin=dict(l=10, r=10, t=15, b=10),
                    height=300,
                    coloraxis_showscale=False,
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(fig_sections, use_container_width=True)
            else:
                st.info("No section labels detected.")

        st.markdown("#### Reading-Order Tone Trajectory")
        st.caption("Three-point smoothed rhetorical tone score across sampled chunks in page order.")
        if not trajectory_df.empty:
            fig_traj = px.line(
                trajectory_df,
                x="chunk_index",
                y="smoothed_tone",
                line_shape="spline",
                markers=True,
                labels={"chunk_index": "Reading Order (Chunk Index)", "smoothed_tone": "Tone Score"},
                hover_data={
                    "chunk_index": True,
                    "section": True,
                    "page": True,
                    "tone_label": True,
                    "text_preview": True,
                    "smoothed_tone": False,
                },
            )
            fig_traj.update_traces(line=dict(color="#3b82f6", width=2.5), marker=dict(size=6, color="#60a5fa"))
            fig_traj.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#161b22",
                font=dict(color="#c9d1d9"),
                margin=dict(l=10, r=10, t=15, b=10),
                height=280,
                yaxis=dict(
                    tickvals=[-0.65, 0.15, 0.45, 0.90],
                    ticktext=["Cautious", "Informative", "Technical", "Assertive"],
                    gridcolor="#30363d",
                    zeroline=True,
                    zerolinecolor="#484f58",
                ),
                xaxis=dict(gridcolor="#21262d"),
            )
            st.plotly_chart(fig_traj, use_container_width=True)
        else:
            st.info("No chunks available for trajectory plotting.")

        st.markdown(f"#### Hedging, Overclaiming and Baseline Counts: {selected_dash_paper}")
        col_b1, col_b2 = st.columns(2)

        with col_b1:
            safe_risk = sanitize_html(profile.get("bias_risk", ""))
            st.markdown(
                f"""
                <div class="panel-card">
                    <div style="font-weight: 700; color: #f0f6fc; margin-bottom: 4px;">
                        Objectivity Indicator: <span style="color: {bias_color};">{profile.get("objectivity_score", 0)}/100</span>
                    </div>
                    <div style="font-size: 0.85rem; color: {bias_color}; margin-bottom: 12px;">{safe_risk}</div>
                    <div style="font-size: 0.82rem; color: #8b949e;">Hedging phrase density</div>
                    <div class="bias-meter"><div class="bias-bar-low" style="width: {min(profile.get('hedging_count', 0) * 12, 100)}%;"></div></div>
                    <div style="font-size: 0.82rem; color: #8b949e; margin-top: 8px;">Overclaiming phrase density</div>
                    <div class="bias-meter"><div class="bias-bar-high" style="width: {min(profile.get('overclaim_count', 0) * 20, 100)}%;"></div></div>
                    <div style="font-size: 0.82rem; color: #8b949e; margin-top: 8px;">Limitation disclosure density</div>
                    <div class="bias-meter"><div class="bias-bar-med" style="width: {min(profile.get('limitation_count', 0) * 15, 100)}%;"></div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_b2:
            st.markdown(
                f"""
                <div class="panel-card">
                    <div style="font-weight: 700; color: #f0f6fc; margin-bottom: 10px;">Raw Phrase Counts</div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 7px;">
                        <span style="color: #8b949e;">Baseline references:</span>
                        <strong>{profile.get('baseline_count', 0)}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 7px;">
                        <span style="color: #8b949e;">Limitation statements:</span>
                        <strong>{profile.get('limitation_count', 0)}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 7px;">
                        <span style="color: #8b949e;">Hedging phrases:</span>
                        <strong>{profile.get('hedging_count', 0)}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 7px;">
                        <span style="color: #8b949e;">Overclaiming phrases:</span>
                        <strong>{profile.get('overclaim_count', 0)}</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between;">
                        <span style="color: #8b949e;">Estimated word count:</span>
                        <strong>{profile.get('total_words', 0):,}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Frequent Domain Terms")
        if concepts:
            tags_html = "".join(
                f'<span class="citation-tag"><strong>{sanitize_html(term)}</strong> ({int(cnt)})</span>'
                for term, cnt in concepts
            )
            st.markdown(f'<div class="panel-card">{tags_html}</div>', unsafe_allow_html=True)
        else:
            st.info("No concepts extracted yet.")

        st.markdown("#### Session Inquiry Tracking")
        with st.container(border=True):
            col_t1, col_t2 = st.columns([2, 1])
            with col_t1:
                tension_color = sanitize_html(inquiry_data["tension_color"])
                tension_label = sanitize_html(inquiry_data["tension_label"])
                st.markdown(
                    f'<div style="font-weight: 600; color: {tension_color};">{tension_label}</div>'
                    f'<div style="font-size: 0.85rem; color: #8b949e; margin: 4px 0 8px 0;">'
                    f'Inquiry tension index: <strong>{inquiry_data["discourse_tension"]}%</strong></div>',
                    unsafe_allow_html=True,
                )
                st.progress(inquiry_data["discourse_tension"] / 100.0)
            with col_t2:
                inv = inquiry_data["agent_invocations"]
                st.caption(
                    f"Queries: {inquiry_data['total_inquiries']} | "
                    f"Debate: {inv['Debate']} | Compare: {inv['Comparison']} | "
                    f"Predict: {inv['Prediction']} | Q&A/Other: {inv['DirectQA']}"
                )

        if show_corpus_matrix:
            st.markdown("### Multi-Paper Comparison Matrix")
            df_corpus = compute_corpus_comparison()
            if not df_corpus.empty:
                st.dataframe(df_corpus, use_container_width=True, hide_index=True)

            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.markdown("#### Cross-Paper Similarity Heatmap")
                sim_df = compute_similarity_matrix()
                if not sim_df.empty and len(papers_in_db) > 1:
                    fig_sim = px.imshow(
                        sim_df,
                        text_auto=True,
                        aspect="auto",
                        color_continuous_scale="Blues",
                        zmin=0.0,
                        zmax=1.0,
                        labels=dict(color="Cosine Sim"),
                    )
                    fig_sim.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#c9d1d9",
                        margin=dict(l=10, r=10, t=15, b=10),
                        height=300,
                    )
                    st.plotly_chart(fig_sim, use_container_width=True)
                else:
                    st.info("Index two or more papers to compute cross-paper cosine similarity.")

            with col_c2:
                st.markdown("#### Comparative Heuristic Indicators")
                comp_rows = []
                for p in papers_in_db:
                    bp = analyze_paper_bias(p)
                    label = p if len(p) <= 24 else p[:21] + "..."
                    comp_rows.append({"Document": label, "Metric": "Composite", "Score": bp.get("quality_score", 0)})
                    comp_rows.append({"Document": label, "Metric": "Rigor", "Score": bp.get("empirical_rigor", 0)})
                    comp_rows.append({"Document": label, "Metric": "Objectivity", "Score": bp.get("objectivity_score", 0)})
                fig_comp = px.bar(
                    pd.DataFrame(comp_rows),
                    x="Document",
                    y="Score",
                    color="Metric",
                    barmode="group",
                    color_discrete_map={"Composite": "#3b82f6", "Rigor": "#2ea043", "Objectivity": "#d29922"},
                )
                fig_comp.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#c9d1d9"),
                    margin=dict(l=10, r=10, t=15, b=10),
                    height=300,
                    yaxis=dict(range=[0, 100]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_comp, use_container_width=True)

    with subtab_ragas:
        st.markdown("### Answer Evaluation (RAGAS-Style Proxy Metrics)")
        st.caption(
            "Session monitoring scores inspired by RAGAS. These are proxy metrics, not a "
            "human-labelled benchmark. The cross-encoder measures relevance, not logical entailment."
        )

        summary = ragas_tracker.get_summary()
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Avg Composite Score", f"{summary['avg_ragas_score']}/100", f"{summary['count']} evaluated")
        r2.metric("Faithfulness (proxy)", f"{summary['avg_faithfulness']}%")
        r3.metric("Answer Relevance (proxy)", f"{summary['avg_answer_relevance']}%")
        r4.metric("Context Precision (proxy)", f"{summary['avg_context_precision']}%")
        r5.metric("Context Recall (proxy)", f"{summary['avg_context_recall']}%")

        col_radar, col_trends = st.columns(2)

        with col_radar:
            st.markdown("##### Latest Response Radar")
            categories = ["Faithfulness", "Answer Relevance", "Context Precision", "Context Recall"]
            if ragas_tracker.history:
                latest = ragas_tracker.history[-1]
                values = [
                    latest.get("faithfulness", 0.0) * 100,
                    latest.get("answer_relevance", 0.0) * 100,
                    latest.get("context_precision", 0.0) * 100,
                    latest.get("context_recall", 0.0) * 100,
                ]
            else:
                values = [0.0, 0.0, 0.0, 0.0]
                st.caption("No queries evaluated yet. Submit a question in Research Chat to populate real values.")

            fig_radar = go.Figure()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=values + [values[0]],
                    theta=categories + [categories[0]],
                    fill="toself",
                    name="Latest Query",
                    line=dict(color="#3b82f6", width=2),
                    fillcolor="rgba(59, 130, 246, 0.22)",
                )
            )
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color="#8b949e"), gridcolor="#30363d"),
                    angularaxis=dict(tickfont=dict(color="#c9d1d9", size=11), gridcolor="#30363d"),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=30, r=30, t=20, b=20),
                height=310,
                showlegend=False,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with col_trends:
            st.markdown("##### Session Score Trend")
            if ragas_tracker.history:
                trend_data = [
                    {
                        "Query": f"Q{i + 1}",
                        "Composite": h["ragas_score"],
                        "Faithfulness": h["faithfulness"] * 100,
                        "Precision": h["context_precision"] * 100,
                    }
                    for i, h in enumerate(ragas_tracker.history)
                ]
                fig_trend = px.line(
                    pd.DataFrame(trend_data),
                    x="Query",
                    y=["Composite", "Faithfulness", "Precision"],
                    markers=True,
                    color_discrete_map={"Composite": "#3b82f6", "Faithfulness": "#2ea043", "Precision": "#d29922"},
                )
                fig_trend.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#161b22",
                    font=dict(color="#c9d1d9"),
                    margin=dict(l=10, r=10, t=20, b=10),
                    height=310,
                    yaxis=dict(range=[0, 100]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("Submit queries in Research Chat to plot evaluation scores over the session.")

        st.markdown("##### Session Evaluation Log")
        if ragas_tracker.history:
            log_rows = [
                {
                    "Query #": f"Q{len(ragas_tracker.history) - i}",
                    "Query": h.get("query", ""),
                    "Composite": f"{h.get('ragas_score', 0):.1f}/100",
                    "Tier": h.get("quality_tier", ""),
                    "Faithfulness (proxy)": f"{h.get('faithfulness', 0) * 100:.1f}%",
                    "High-Overlap Claims": f"{h.get('verified_claims', 0)} / {h.get('total_claims', 0)}",
                }
                for i, h in enumerate(reversed(ragas_tracker.history))
            ]
            st.dataframe(pd.DataFrame(log_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No queries evaluated in this session yet.")


# ═════════════════════════════════════════════════════════════
# TAB 3: System Health
# ═════════════════════════════════════════════════════════════
with tab_telemetry:
    st.markdown("### System Health and Metrics")
    st.caption("Runtime operation counts, error rate, uptime, and average latencies.")

    health_stat = metrics.get_health()
    ragas_stat = ragas_tracker.get_summary()

    st.markdown("#### Evaluation Summary (Proxy Metrics)")
    rm1, rm2, rm3, rm4 = st.columns(4)
    rm1.metric("Avg Composite Score", f"{ragas_stat['avg_ragas_score']}/100", f"{ragas_stat['count']} evaluated")
    rm2.metric("Faithfulness (proxy)", f"{ragas_stat['avg_faithfulness']}%")
    rm3.metric("Context Precision (proxy)", f"{ragas_stat['avg_context_precision']}%")
    rm4.metric("High-Faithfulness Share (>=85%)", f"{ragas_stat['high_faithfulness_rate']}%")

    st.markdown("#### Pipeline Health")
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Status", health_stat["status"].upper())
    mc2.metric("Total Operations", health_stat["total_requests"])
    mc3.metric("Uptime", f"{health_stat['uptime_seconds']}s")
    mc4.metric("Error Rate", f"{health_stat['error_rate_pct']}%")

    st.markdown("#### Operation Latency Summary")
    op_summaries = metrics.get_op_summary()
    if op_summaries:
        summary_rows = [
            {
                "Operation": k,
                "Calls": v["count"],
                "Avg Latency (ms)": v["avg_ms"],
                "Errors": v["errors"],
            }
            for k, v in op_summaries.items()
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No operations recorded in this session yet.")
