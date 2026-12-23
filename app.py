"""
app.py — ResearchRadar Streamlit Application.

Workspace layout:
  - Sidebar (Library): PDF upload (50 MB / 500 pages), paper scope selector,
    indexed paper management, auto-eval toggle, and runtime status.
  - Four top-level tabs: Research | Paper Analysis | Evals | Health.
  - Inside Research: 2-column Chat + Live Evidence Panel (clicking any citation
    or workflow node button displays its verbatim source passage on the right).
  - Normal Q&A streams live from Google Gemini; /workflow displays live stage
    progress; heavy proxy evaluation runs on demand (or when auto-eval is on).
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

from core.agents.query_router import (
    _augment_followup_query,
    detect_mentioned_papers,
    parse_and_route_query,
)
from core.agents.workflow.renderer import render_workflow_card
from core.config import ENABLE_RERANKING, MAX_PDF_PAGES, MAX_PDF_SIZE_MB, has_gemini_api_key
from core.engine import (
    clear_database,
    delete_paper,
    get_all_chunks,
    get_indexed_papers,
    hybrid_search,
    ingest_paper,
)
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
from core.evaluation.ragas_eval import RAGASEvaluator, evaluate_rag_response
from core.infra.logger import get_logger
from core.infra.metrics import metrics
from core.infra.security import (
    ValidationError,
    sanitize_filename,
    sanitize_html,
    sanitize_user_input,
    validate_pdf_upload,
)
from core.ingestion.embedder import get_embed_model
from core.rag.llm_handler import stream_llm_response
from core.rag.reranker import get_cross_encoder
from core.theme import PALETTE
from core.ui import inject_clean_css
from memory.conversation import ConversationMemory
from memory.workflow_cache import WorkflowCache

log = get_logger("app")


@st.cache_resource(show_spinner=False)
def _load_embedding_model_cached():
    """Caches the local embedding model singleton across Streamlit reruns."""
    return get_embed_model()


@st.cache_resource(show_spinner=False)
def _load_reranker_cached():
    """Caches the local cross-encoder singleton across Streamlit reruns."""
    return get_cross_encoder() if ENABLE_RERANKING else None


def _upload_key(uploaded_file) -> str:
    """Returns a unique key for a Streamlit UploadedFile instance."""
    fid = getattr(uploaded_file, "file_id", None)
    if fid:
        return str(fid)
    return f"{sanitize_filename(uploaded_file.name)}:{getattr(uploaded_file, 'size', 0)}"


def _set_selected_evidence(payload: dict) -> None:
    st.session_state.selected_evidence = payload


def _lookup_chunk_for_citation(cit: dict, chunks: list[dict]) -> dict | None:
    paper = cit.get("paper", "")
    page = cit.get("page")
    for c in chunks or []:
        c_title = c.get("paper_title", c.get("paper_name", ""))
        if c_title == paper and c.get("page") == page:
            return c
    for c in chunks or []:
        if c.get("page") == page:
            return c
    return chunks[0] if chunks else None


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
            <div id="mermaid-box-{idx}" style="background: {PALETTE["bg_surface"]}; padding: 16px; border-radius: 8px; border: 1px solid {PALETTE["border"]}; text-align: center; overflow: auto;">
                <pre class="mermaid" style="background: transparent; color: {PALETTE["text_primary"]};">{escaped_code}</pre>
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
                        lineColor: '{PALETTE["text_muted"]}'
                    }}
                }});
            </script>
            """
            components.html(html_code, height=360, scrolling=True)
            with st.expander("View Mermaid source"):
                st.code(clean_code, language="mermaid")


def render_clickable_citations(citations: list[dict], chunks: list[dict], msg_index: int) -> None:
    """Renders clickable citation buttons that open the source passage in the Evidence panel."""
    if not citations:
        return
    st.caption("Citations (click to inspect in Evidence panel):")
    n_cols = min(3, max(1, len(citations)))
    cols = st.columns(n_cols)
    for idx, cit in enumerate(citations):
        paper = str(cit.get("paper", "Paper"))
        short_paper = paper if len(paper) <= 20 else paper[:17] + "..."
        page = cit.get("page", 1)
        sec = cit.get("section", "General")
        label = f"{short_paper} · p.{page}"
        score_label = ""
        if cit.get("cross_score") is not None:
            score_label = f"Re-rank: {float(cit['cross_score']):.2f}"
        elif cit.get("rrf_score") is not None:
            score_label = f"RRF: {float(cit['rrf_score']):.4f}"

        with cols[idx % n_cols]:
            if st.button(label, key=f"cit_btn_{msg_index}_{idx}", help=f"{paper} (p. {page}, {sec})", use_container_width=True):
                matched = _lookup_chunk_for_citation(cit, chunks)
                _set_selected_evidence({
                    "title": f"{paper} — Page {page}",
                    "paper": paper,
                    "page": page,
                    "section": matched.get("section", sec) if matched else sec,
                    "sources": matched.get("sources", cit.get("sources", [])) if matched else cit.get("sources", []),
                    "score_label": score_label,
                    "status": "Retrieved supporting chunk" if matched else "Passage unavailable",
                    "text": matched.get("text", cit.get("snippet", "")) if matched else cit.get("snippet", ""),
                })


def render_ragas_scorecard(ragas: dict | None, msg: dict | None = None, msg_index: int = 0) -> None:
    """Renders proxy evaluation scorecard or an on-demand 'Run proxy eval' button."""
    if not ragas:
        if msg is not None and msg.get("chunks") and msg.get("content"):
            if st.button("Run proxy eval", key=f"eval_btn_{msg_index}"):
                with st.spinner("Computing RAGAS-style proxy scores..."):
                    eval_q = msg.get("eval_query") or msg.get("user_query", "")
                    score_res = evaluate_rag_response(
                        eval_q,
                        msg["content"],
                        msg["chunks"],
                        tracker=st.session_state.ragas_tracker,
                    )
                    msg["ragas"] = score_res
                st.rerun()
        return

    score = ragas.get("ragas_score", 0.0)
    tier = sanitize_html(ragas.get("quality_tier", ""))
    tier_color = sanitize_html(ragas.get("tier_color", PALETTE["blue"]))
    faith = round(ragas.get("faithfulness", 0.0) * 100, 1)
    relev = round(ragas.get("answer_relevance", 0.0) * 100, 1)
    prec = round(ragas.get("context_precision", 0.0) * 100, 1)
    rec = round(ragas.get("context_recall", 0.0) * 100, 1)

    st.markdown(
        f"""
        <div class="eval-bar">
            <span style="font-weight: 700; color: {tier_color};">Proxy Eval: {score}/100</span>
            <span style="color: {PALETTE["text_muted"]};"> ({tier})</span>
            &nbsp;|&nbsp;
            Faithfulness: <strong>{faith}%</strong>
            · Relevance: <strong>{relev}%</strong>
            · Precision: <strong>{prec}%</strong>
            · Recall: <strong>{rec}%</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("View proxy evaluation details"):
        st.caption(
            "Heuristic RAGAS-style proxy scores for monitoring (not a human-labelled benchmark). "
            "The cross-encoder measures relevance, not logical entailment."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Faithfulness (proxy)", f"{faith}%")
        m2.metric("Answer Relevance (proxy)", f"{relev}%")
        m3.metric("Context Precision (proxy)", f"{prec}%")
        m4.metric("Context Recall (proxy)", f"{rec}%")

        claims = ragas.get("claims_audit", [])
        if claims:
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
                    "Paper": str(c.get("paper", ""))[:30],
                    "Page": c.get("page", 0),
                }
                for idx, c in enumerate(claims)
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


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
            render_workflow_card(
                msg["workflow_data"],
                key_prefix=f"wf_{msg_index}",
                on_select_evidence=_set_selected_evidence,
            )
        else:
            render_content_with_visual_mermaid(msg.get("content", ""))
            render_clickable_citations(msg.get("citations", []), msg.get("chunks", []), msg_index)
        render_ragas_scorecard(msg.get("ragas"), msg=msg, msg_index=msg_index)


def render_evidence_panel() -> None:
    """Renders the right-hand source passage & grounding inspector."""
    st.markdown("#### Evidence Panel")
    ev = st.session_state.get("selected_evidence")
    if not ev:
        st.info("Click any citation button or workflow node button to inspect its source passage, page, and section here.")
        return

    sources_str = ", ".join(ev.get("sources") or []) or "Hybrid"
    score_line = f" · {sanitize_html(ev['score_label'])}" if ev.get("score_label") else ""
    st.markdown(
        f"""
        <div class="panel-card" style="border-left: 3px solid {PALETTE["blue"]};">
            <div style="font-size: 0.72rem; color: {PALETTE["text_muted"]}; text-transform: uppercase; font-weight: 700;">
                {sanitize_html(ev.get("status", "Source Passage"))}
            </div>
            <div style="font-weight: 700; color: {PALETTE["text_primary"]}; margin: 4px 0;">
                {sanitize_html(ev.get("title", "Selected Source"))}
            </div>
            <div style="font-size: 0.80rem; color: {PALETTE["text_muted"]};">
                Page: <strong style="color:{PALETTE["text_secondary"]};">{sanitize_html(ev.get("page", 1))}</strong> ·
                Section: <strong style="color:{PALETTE["text_secondary"]};">{sanitize_html(ev.get("section", "General"))}</strong><br>
                Channel: <strong style="color:{PALETTE["text_secondary"]};">{sanitize_html(sources_str)}</strong>{score_line}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    passage = ev.get("text") or "No passage text available for this item."
    st.text_area("Source passage", value=passage, height=340, disabled=True, label_visibility="collapsed")
    if st.button("Clear selection", use_container_width=True, key="clear_ev_btn"):
        st.session_state.selected_evidence = None
        st.rerun()


def _stream_qa_answer(
    query: str,
    active_filter: str | None,
    papers_in_db: list[str],
    history_prompt: str,
    prev_query: str,
    auto_eval: bool,
) -> dict:
    """Handles normal Q&A with live token streaming from Google Gemini."""
    mentioned = detect_mentioned_papers(query, papers_in_db)
    effective_filter = active_filter or (mentioned[0] if len(mentioned) == 1 else None)
    retrieval_query = _augment_followup_query(query, prev_query)

    _load_embedding_model_cached()
    _load_reranker_cached()
    chunks = hybrid_search(retrieval_query, top_k=7, paper_filter=effective_filter)

    system_prompt = """You are ResearchRadar, a strict document-grounded research assistant.
RULES:
1. Answer ONLY the specific question asked, concisely and directly — no filler or unrequested sections.
2. Use ONLY the provided context passages. Never use outside assumptions or invent facts, numbers, or citations.
3. Cite every factual claim as (Paper: Title | Page: X).
4. If the passages do not answer the question, reply: "The uploaded paper(s) do not contain information to address this question." """

    stream_meta: dict = {}

    def _gen():
        gen = stream_llm_response(system_prompt, query, chunks, conversation_history=history_prompt)
        try:
            while True:
                piece = next(gen)
                yield piece
        except StopIteration as stop:
            if isinstance(stop.value, dict):
                stream_meta.update(stop.value)

    with st.container(border=True):
        st.markdown('<span class="agent-badge agent-badge-qa">Grounded Research Q&A</span>', unsafe_allow_html=True)
        streamed_text = st.write_stream(_gen())

    full_text = str(stream_meta.get("content") or streamed_text or "").strip()
    ragas_res = None
    if auto_eval and chunks and full_text:
        with st.spinner("Computing proxy evaluation scores..."):
            ragas_res = evaluate_rag_response(
                query,
                full_text,
                chunks,
                tracker=st.session_state.ragas_tracker,
            )

    return {
        "role": "assistant",
        "agent": "qa",
        "agent_title": "Grounded Research Q&A",
        "badge_class": "agent-badge-qa",
        "content": full_text,
        "citations": stream_meta.get("citations", []),
        "chunks": stream_meta.get("chunks", chunks),
        "ragas": ragas_res,
        "is_fallback": stream_meta.get("is_fallback", False),
        "model": stream_meta.get("model", ""),
        "workflow_data": None,
        "eval_query": query,
        "user_query": query,
    }


# ─── Page Setup ───────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchRadar",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_clean_css()

# ─── Session State Initialization (per-user isolated state) ───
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
if "ragas_tracker" not in st.session_state:
    st.session_state.ragas_tracker = RAGASEvaluator()
if "selected_evidence" not in st.session_state:
    st.session_state.selected_evidence = None
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ─── Sidebar: Library & Controls ──────────────────────────────
with st.sidebar:
    st.markdown('<div class="brand-title">ResearchRadar</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">Hybrid RAG Research Assistant</div>', unsafe_allow_html=True)
    st.divider()

    st.markdown("### Library")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Accepted: text-based PDFs up to {MAX_PDF_SIZE_MB} MB and {MAX_PDF_PAGES} pages.",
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
                        _load_embedding_model_cached()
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

    active_filter = None
    if not papers_in_db:
        st.info("No papers indexed yet. Upload a PDF above.")
    else:
        paper_options = ["All Papers"] + papers_in_db
        selected_filter = st.selectbox("Paper pick (search scope)", paper_options, index=0, key="qa_scope")
        active_filter = None if selected_filter == "All Papers" else selected_filter

        for p in papers_in_db:
            c1, c2 = st.columns([4, 1])
            with c1:
                st.text(p)
            with c2:
                if st.button("Del", key=f"del_{p}", help=f"Delete {p}"):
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
            st.session_state.ragas_tracker.clear()
            st.session_state.selected_evidence = None
            st.rerun()

    st.divider()
    auto_eval = st.checkbox(
        "Auto-run proxy evals",
        value=False,
        help="Off by default for faster Q&A. Run evaluation on demand from any response or turn this on.",
    )
    if has_gemini_api_key():
        st.caption("Status: Gemini API key configured (retrieved passages sent to Google Gemini).")
    else:
        st.caption("Status: Offline fallback mode (no API key configured; retrieved passages only).")
    health = metrics.get_health()
    st.caption(f"Uptime: {health['uptime_seconds']}s | Ops: {health['total_requests']}")


# ─── Empty State ──────────────────────────────────────────────
if not papers_in_db:
    st.markdown(
        f"""
        <div class="panel-card" style="padding: 28px 24px;">
            <h2 style="margin-top: 0; color: {PALETTE["text_primary"]};">ResearchRadar</h2>
            <p style="color: {PALETTE["text_muted"]}; max-width: 680px; line-height: 1.6;">
                Upload one or more text-based research PDFs in the sidebar to index them locally with
                all-MiniLM-L6-v2 embeddings, ChromaDB, and BM25. Search uses Reciprocal Rank Fusion
                and cross-encoder re-ranking. Retrieved passages are sent to Google Gemini when a valid
                key is configured; otherwise, offline mode displays retrieved passages only.
            </p>
            <div style="margin-top: 12px;">
                <span class="citation-tag"><code>/debate &lt;claim&gt;</code></span>
                <span class="citation-tag"><code>/compare &lt;A vs B&gt;</code></span>
                <span class="citation-tag"><code>/workflow &lt;intent&gt;</code></span>
                <span class="citation-tag"><code>/summarize</code></span>
                <span class="citation-tag"><code>/predict &lt;topic&gt;</code></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ─── Four Top-Level Tabs: Research | Paper Analysis | Evals | Health ───
tab_research, tab_dashboard, tab_evals, tab_health = st.tabs([
    "Research",
    "Paper Analysis",
    "Evals",
    "Health",
])


# ═════════════════════════════════════════════════════════════
# TAB 1: Research (Chat + Live Evidence Panel)
# ═════════════════════════════════════════════════════════════
with tab_research:
    col_chat, col_ev = st.columns([3, 1.35], gap="medium")

    with col_chat:
        # Command buttons bar
        cmd_cols = st.columns([1, 1, 1, 1, 1, 1])
        with cmd_cols[0]:
            if st.button("Workflow", key="cmd_wf", use_container_width=True, help="Run /workflow on selected paper"):
                st.session_state.pending_prompt = "/workflow generate the model architecture"
        with cmd_cols[1]:
            if st.button("Motive", key="cmd_motive", use_container_width=True, help="Problem-to-solution workflow"):
                st.session_state.pending_prompt = "/workflow explain the research motive"
        with cmd_cols[2]:
            if st.button("Summarize", key="cmd_sum", use_container_width=True, help="Summarize selected paper"):
                st.session_state.pending_prompt = "/summarize"
        with cmd_cols[3]:
            if st.button("Debate", key="cmd_deb", use_container_width=True, help="Challenge paper claims"):
                st.session_state.pending_prompt = "/debate The proposed approach outperforms baselines in all settings"
        with cmd_cols[4]:
            if st.button("Compare", key="cmd_cmp", use_container_width=True, help="Compare indexed papers"):
                st.session_state.pending_prompt = "/compare"
        with cmd_cols[5]:
            if st.button("Clear", key="cmd_clr", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.conversation_memory.clear()
                st.session_state.workflow_cache.clear()
                st.session_state.selected_evidence = None
                st.rerun()

        chat_display = st.container()
        typed_prompt = st.chat_input(
            "Ask a question or use /workflow, /debate, /compare, /summarize, /predict"
        )
        raw_prompt = typed_prompt or st.session_state.pending_prompt
        if st.session_state.pending_prompt:
            st.session_state.pending_prompt = None

        with chat_display:
            if not st.session_state.chat_history and not raw_prompt:
                st.info(
                    "Ask a question about the indexed papers, click a command button above, or type "
                    "`/workflow generate the model architecture`, `/debate <stance>`, `/compare <A vs B>`, "
                    "`/summarize`, or `/predict <topic>`."
                )

            for idx, msg in enumerate(st.session_state.chat_history):
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="user-msg-box"><strong>You:</strong><br>{html.escape(msg["content"])}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    render_assistant_message(msg, msg_index=idx)

            if raw_prompt:
                q = sanitize_user_input(raw_prompt.strip())
                if q:
                    history_prompt = st.session_state.conversation_memory.get_history_prompt()
                    prev_query = st.session_state.conversation_memory.get_last_user_query()
                    cached_wf = st.session_state.workflow_cache.get(active_filter)

                    st.session_state.chat_history.append({"role": "user", "content": q})
                    st.markdown(
                        f'<div class="user-msg-box"><strong>You:</strong><br>{html.escape(q)}</div>',
                        unsafe_allow_html=True,
                    )

                    low_q = q.lower()
                    is_slash = low_q.startswith(
                        ("/debate", "/adversarial", "/compare", "/diff", "/contrast",
                         "/workflow", "/architecture", "/pipeline", "/table",
                         "/summarize", "/summeris", "/summary", "/predict", "/future")
                    )
                    is_workflow = low_q.startswith(("/workflow", "/architecture", "/pipeline", "/table"))

                    if not is_slash:
                        # Stream normal Q&A answers live
                        assistant_msg = _stream_qa_answer(
                            q, active_filter, papers_in_db, history_prompt, prev_query, auto_eval
                        )
                        # Auto-rerun so clickable citations & Evidence panel stay synced
                        st.session_state.chat_history.append(assistant_msg)
                        st.session_state.conversation_memory.add_turn(q, assistant_msg["content"], "qa")
                        st.rerun()
                    elif is_workflow:
                        _load_embedding_model_cached()
                        _load_reranker_cached()
                        with st.status("Running /workflow agent...", expanded=True) as status_box:
                            def _progress(step_msg: str) -> None:
                                status_box.write(f"- {step_msg}")

                            routed = parse_and_route_query(
                                q,
                                active_filter,
                                papers_in_db,
                                conversation_history=history_prompt,
                                previous_query=prev_query,
                                cached_workflow=cached_wf,
                                eval_tracker=st.session_state.ragas_tracker,
                                run_eval=auto_eval,
                                progress_callback=_progress,
                            )
                            status_box.update(label="Workflow complete", state="complete", expanded=False)
                        wf_data = routed.get("workflow_data")
                        if wf_data and wf_data.get("paper_id") and wf_data.get("workflow"):
                            st.session_state.workflow_cache.store(wf_data["paper_id"], wf_data)
                        assistant_msg = {
                            "role": "assistant",
                            "agent": routed["agent"],
                            "agent_title": routed["agent_title"],
                            "badge_class": routed["badge_class"],
                            "content": routed["content"],
                            "citations": routed.get("citations", []),
                            "chunks": routed.get("chunks", []),
                            "ragas": routed.get("ragas"),
                            "is_fallback": routed.get("is_fallback", False),
                            "model": routed.get("model", ""),
                            "workflow_data": wf_data,
                            "eval_query": routed.get("eval_query", q),
                            "user_query": q,
                        }
                        st.session_state.chat_history.append(assistant_msg)
                        st.session_state.conversation_memory.add_turn(q, assistant_msg["content"], routed["agent"])
                        st.rerun()
                    else:
                        _load_embedding_model_cached()
                        _load_reranker_cached()
                        with st.spinner("Retrieving passages and generating response..."):
                            routed = parse_and_route_query(
                                q,
                                active_filter,
                                papers_in_db,
                                conversation_history=history_prompt,
                                previous_query=prev_query,
                                cached_workflow=cached_wf,
                                eval_tracker=st.session_state.ragas_tracker,
                                run_eval=auto_eval,
                            )
                        assistant_msg = {
                            "role": "assistant",
                            "agent": routed["agent"],
                            "agent_title": routed["agent_title"],
                            "badge_class": routed["badge_class"],
                            "content": routed["content"],
                            "citations": routed.get("citations", []),
                            "chunks": routed.get("chunks", []),
                            "ragas": routed.get("ragas"),
                            "is_fallback": routed.get("is_fallback", False),
                            "model": routed.get("model", ""),
                            "workflow_data": routed.get("workflow_data"),
                            "eval_query": routed.get("eval_query", q),
                            "user_query": q,
                        }
                        st.session_state.chat_history.append(assistant_msg)
                        st.session_state.conversation_memory.add_turn(q, assistant_msg["content"], routed["agent"])
                        st.rerun()

    with col_ev:
        render_evidence_panel()


# ═════════════════════════════════════════════════════════════
# TAB 2: Paper Analysis
# ═════════════════════════════════════════════════════════════
with tab_dashboard:
    st.markdown("### Paper Profile and Rhetorical Analysis")
    st.caption(
        "Heuristic indicators derived from phrase counts and embeddings. "
        "Use these as aids to reading, not as expert judgements of paper quality."
    )

    col_p_sel, col_p_opt = st.columns([3, 2])
    with col_p_sel:
        selected_dash_paper = st.selectbox("Select paper", papers_in_db, index=0, key="dash_paper_select")
    with col_p_opt:
        st.write("")
        st.write("")
        show_corpus_matrix = st.checkbox("Show multi-paper comparison matrix", value=False, key="chk_show_corpus_matrix")

    selected_chunks = get_all_chunks(paper_name=selected_dash_paper, include_embeddings=False)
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
    safe_tier_color = sanitize_html(profile.get("quality_color", PALETTE["blue"]))

    st.markdown(
        f"""
        <div class="panel-card" style="border-left: 3px solid {PALETTE["blue"]};">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                <div>
                    <div style="font-size: 0.74rem; color: {PALETTE["text_muted"]}; font-weight: 600; text-transform: uppercase;">Selected Paper</div>
                    <div style="font-size: 1.15rem; font-weight: 700; color: {PALETTE["text_primary"]};">{safe_paper}</div>
                    <div style="font-size: 0.85rem; color: {PALETTE["text_muted"]};">
                        Title: <strong style="color: {PALETTE["text_secondary"]};">{safe_title}</strong> ·
                        Pages: <strong style="color: {PALETTE["text_secondary"]};">{profile.get('total_pages', 0)}</strong> ·
                        Chunks: <strong style="color: {PALETTE["text_secondary"]};">{profile.get('total_chunks', 0):,}</strong> ·
                        Est. words: <strong style="color: {PALETTE["text_secondary"]};">{profile.get('total_words', 0):,}</strong>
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
    c1.markdown(
        f'<div class="metric-card"><div class="metric-num" style="color: {safe_tier_color};">{profile.get("quality_score", 0)}/100</div>'
        f'<div class="metric-title">Composite Indicator</div></div>',
        unsafe_allow_html=True,
    )
    bias_color = sanitize_html(profile.get("bias_color", PALETTE["green"]))
    c2.markdown(
        f'<div class="metric-card"><div class="metric-num" style="color: {bias_color};">{profile.get("objectivity_score", 0)}/100</div>'
        f'<div class="metric-title">Objectivity Indicator</div></div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        f'<div class="metric-card"><div class="metric-num" style="color: {PALETTE["blue_soft"]};">{profile.get("empirical_rigor", 0)}/100</div>'
        f'<div class="metric-title">Rigor Indicator</div></div>',
        unsafe_allow_html=True,
    )
    c4.markdown(
        f'<div class="metric-card"><div class="metric-num" style="color: {PALETTE["teal"]};">{dom_tone_pct:.0f}%</div>'
        f'<div class="metric-title">Dominant Tone: {sanitize_html(dom_tone_name.split()[0])}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("")
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.markdown("#### Rhetorical Tone Distribution")
        df_stance = pd.DataFrame(list(stance.items()), columns=["Tone", "Percentage"])
        fig_tone = px.pie(
            df_stance,
            values="Percentage",
            names="Tone",
            hole=0.55,
            color="Tone",
            color_discrete_map={
                "Informative & Objective": PALETTE["blue"],
                "Technical & Methodological": PALETTE["teal"],
                "Assertive / SOTA Claims": PALETTE["amber"],
                "Cautious & Critical": PALETTE["red"],
            },
        )
        fig_tone.update_traces(textinfo="percent", textposition="inside")
        fig_tone.update_layout(
            annotations=[dict(
                text=f"<b>{dom_tone_pct:.0f}%</b><br>{html.escape(dom_tone_name.split()[0])}",
                x=0.5, y=0.5, showarrow=False, font=dict(color=PALETTE["text_primary"], size=14),
            )],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=PALETTE["text_secondary"]),
            margin=dict(l=10, r=10, t=15, b=10),
            height=300,
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_tone, use_container_width=True)

    with col_chart2:
        st.markdown("#### Section Volume Breakdown")
        if sections:
            df_sections = pd.DataFrame(list(sections.items()), columns=["Section", "Chunks"])
            fig_sections = px.bar(
                df_sections,
                x="Chunks",
                y="Section",
                orientation="h",
                color="Chunks",
                color_continuous_scale=[[0, PALETTE["blue_deep"]], [1.0, PALETTE["blue"]]],
            )
            fig_sections.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=PALETTE["text_secondary"]),
                margin=dict(l=10, r=10, t=15, b=10),
                height=300,
                coloraxis_showscale=False,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_sections, use_container_width=True)
        else:
            st.info("No section labels detected.")

    st.markdown("#### Reading-Order Tone Trajectory")
    if not trajectory_df.empty:
        fig_traj = px.line(
            trajectory_df,
            x="chunk_index",
            y="smoothed_tone",
            line_shape="spline",
            markers=True,
            labels={"chunk_index": "Reading Order (Chunk Index)", "smoothed_tone": "Tone Score"},
            hover_data={"chunk_index": True, "section": True, "page": True, "tone_label": True, "text_preview": True, "smoothed_tone": False},
        )
        fig_traj.update_traces(line=dict(color=PALETTE["blue"], width=2.5), marker=dict(size=6, color=PALETTE["blue_soft"]))
        fig_traj.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=PALETTE["bg_surface"],
            font=dict(color=PALETTE["text_secondary"]),
            margin=dict(l=10, r=10, t=15, b=10),
            height=280,
            yaxis=dict(tickvals=[-0.65, 0.15, 0.45, 0.90], ticktext=["Cautious", "Informative", "Technical", "Assertive"], gridcolor=PALETTE["border"], zeroline=True, zerolinecolor=PALETTE["text_muted"]),
            xaxis=dict(gridcolor=PALETTE["bg_elevated"]),
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.markdown(
            f"""
            <div class="panel-card">
                <div style="font-weight: 700; color: {PALETTE["text_primary"]}; margin-bottom: 4px;">
                    Objectivity Indicator: <span style="color: {bias_color};">{profile.get("objectivity_score", 0)}/100</span>
                </div>
                <div style="font-size: 0.85rem; color: {bias_color}; margin-bottom: 12px;">{sanitize_html(profile.get("bias_risk", ""))}</div>
                <div style="font-size: 0.82rem; color: {PALETTE["text_muted"]};">Hedging phrase density</div>
                <div class="bias-meter"><div class="bias-bar-low" style="width: {min(profile.get('hedging_count', 0) * 12, 100)}%;"></div></div>
                <div style="font-size: 0.82rem; color: {PALETTE["text_muted"]}; margin-top: 8px;">Overclaiming phrase density</div>
                <div class="bias-meter"><div class="bias-bar-high" style="width: {min(profile.get('overclaim_count', 0) * 20, 100)}%;"></div></div>
                <div style="font-size: 0.82rem; color: {PALETTE["text_muted"]}; margin-top: 8px;">Limitation disclosure density</div>
                <div class="bias-meter"><div class="bias-bar-med" style="width: {min(profile.get('limitation_count', 0) * 15, 100)}%;"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b2:
        st.markdown(
            f"""
            <div class="panel-card">
                <div style="font-weight: 700; color: {PALETTE["text_primary"]}; margin-bottom: 10px;">Raw Phrase Counts</div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 7px;"><span style="color: {PALETTE["text_muted"]};">Baseline references:</span><strong>{profile.get('baseline_count', 0)}</strong></div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 7px;"><span style="color: {PALETTE["text_muted"]};">Limitation statements:</span><strong>{profile.get('limitation_count', 0)}</strong></div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 7px;"><span style="color: {PALETTE["text_muted"]};">Hedging phrases:</span><strong>{profile.get('hedging_count', 0)}</strong></div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 7px;"><span style="color: {PALETTE["text_muted"]};">Overclaiming phrases:</span><strong>{profile.get('overclaim_count', 0)}</strong></div>
                <div style="display: flex; justify-content: space-between;"><span style="color: {PALETTE["text_muted"]};">Estimated word count:</span><strong>{profile.get('total_words', 0):,}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Frequent Domain Terms")
    if concepts:
        tags_html = "".join(f'<span class="citation-tag"><strong>{sanitize_html(term)}</strong> ({int(cnt)})</span>' for term, cnt in concepts)
        st.markdown(f'<div class="panel-card">{tags_html}</div>', unsafe_allow_html=True)

    st.markdown("#### Session Inquiry Tracking")
    with st.container(border=True):
        col_t1, col_t2 = st.columns([2, 1])
        with col_t1:
            st.markdown(
                f'<div style="font-weight: 600; color: {sanitize_html(inquiry_data["tension_color"])};">{sanitize_html(inquiry_data["tension_label"])}</div>'
                f'<div style="font-size: 0.85rem; color: {PALETTE["text_muted"]}; margin: 4px 0 8px 0;">Inquiry tension index: <strong>{inquiry_data["discourse_tension"]}%</strong></div>',
                unsafe_allow_html=True,
            )
            st.progress(inquiry_data["discourse_tension"] / 100.0)
        with col_t2:
            inv = inquiry_data["agent_invocations"]
            st.caption(f"Queries: {inquiry_data['total_inquiries']} | Debate: {inv['Debate']} | Compare: {inv['Comparison']} | Predict: {inv['Prediction']} | Q&A/Other: {inv['DirectQA']}")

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
                    color_continuous_scale=[[0.0, PALETTE["bg_surface"]], [1.0, PALETTE["blue"]]],
                    zmin=0.0,
                    zmax=1.0,
                    labels=dict(color="Cosine Sim"),
                )
                fig_sim.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color=PALETTE["text_secondary"], margin=dict(l=10, r=10, t=15, b=10), height=300)
                st.plotly_chart(fig_sim, use_container_width=True)
            else:
                st.info("Index two or more papers to compute cross-paper cosine similarity.")
        with col_c2:
            st.markdown("#### Comparative Heuristic Indicators")
            comp_rows = []
            for p in papers_in_db:
                bp = analyze_paper_bias(p, chunks=get_all_chunks(paper_name=p, include_embeddings=False))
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
                color_discrete_map={
                    "Composite": PALETTE["blue"],
                    "Rigor": PALETTE["green"],
                    "Objectivity": PALETTE["amber"],
                },
            )
            fig_comp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor=PALETTE["bg_surface"],
                font=dict(color=PALETTE["text_secondary"]),
                margin=dict(l=10, r=10, t=15, b=10),
                height=300,
                yaxis=dict(range=[0, 100], gridcolor=PALETTE["border"]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_comp, use_container_width=True)


# ═════════════════════════════════════════════════════════════
# TAB 3: Evals (Per-session RAGAS-style proxy metrics)
# ═════════════════════════════════════════════════════════════
with tab_evals:
    st.markdown("### Evaluation (Session-Scoped Proxy Metrics)")
    st.caption(
        "Live monitoring scores isolated to this browser session. These are RAGAS-style proxy "
        "metrics, not a human-labelled benchmark. Run them on demand from any response in Research "
        "or enable 'Auto-run proxy evals' in the sidebar."
    )

    tracker = st.session_state.ragas_tracker
    summary = tracker.get_summary()
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric(
        "Avg Composite Score",
        f"{summary['avg_ragas_score']}/100",
        f"{summary['count']} evaluated",
        delta_color="off",
    )
    r2.metric("Faithfulness (proxy)", f"{summary['avg_faithfulness']}%")
    r3.metric("Answer Relevance (proxy)", f"{summary['avg_answer_relevance']}%")
    r4.metric("Context Precision (proxy)", f"{summary['avg_context_precision']}%")
    r5.metric("Context Recall (proxy)", f"{summary['avg_context_recall']}%")

    col_radar, col_trends = st.columns(2)
    with col_radar:
        st.markdown("##### Latest Response Radar")
        categories = ["Faithfulness", "Answer Relevance", "Context Precision", "Context Recall"]
        if tracker.history:
            latest = tracker.history[-1]
            values = [
                latest.get("faithfulness", 0.0) * 100,
                latest.get("answer_relevance", 0.0) * 100,
                latest.get("context_precision", 0.0) * 100,
                latest.get("context_recall", 0.0) * 100,
            ]
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                line=dict(color=PALETTE["blue"], width=2),
                fillcolor="rgba(75, 139, 244, 0.28)",
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor=PALETTE["bg_surface"],
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100],
                        tickvals=[25, 50, 75, 100],
                        tickfont=dict(color=PALETTE["text_muted"], size=10),
                        gridcolor=PALETTE["border"],
                        linecolor=PALETTE["border"],
                    ),
                    angularaxis=dict(
                        tickfont=dict(color=PALETTE["text_secondary"], size=11),
                        gridcolor=PALETTE["border"],
                        linecolor=PALETTE["border"],
                    ),
                ),
                font=dict(color=PALETTE["text_secondary"]),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=45, r=45, t=25, b=25),
                height=310,
                showlegend=False,
            )
            st.plotly_chart(fig_radar, use_container_width=True)
        else:
            st.info(
                "No responses evaluated yet. Ask a question in **Research** and click "
                "**Run proxy eval** (or enable **Auto-run proxy evals** in the sidebar)."
            )

    with col_trends:
        st.markdown("##### Session Score Trend")
        if tracker.history:
            trend_data = [
                {
                    "Query": f"Q{i + 1}",
                    "Composite": h["ragas_score"],
                    "Faithfulness": h["faithfulness"] * 100,
                    "Precision": h["context_precision"] * 100,
                }
                for i, h in enumerate(tracker.history)
            ]
            fig_trend = px.line(
                pd.DataFrame(trend_data), x="Query",
                y=["Composite", "Faithfulness", "Precision"], markers=True,
                color_discrete_map={
                    "Composite": PALETTE["blue"],
                    "Faithfulness": PALETTE["green"],
                    "Precision": PALETTE["amber"],
                },
            )
            fig_trend.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor=PALETTE["bg_surface"],
                font=dict(color=PALETTE["text_secondary"]),
                margin=dict(l=10, r=10, t=20, b=10),
                height=310,
                yaxis=dict(range=[0, 100], gridcolor=PALETTE["border"]),
                xaxis=dict(gridcolor=PALETTE["bg_elevated"]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info("Run proxy evaluation on a response in Research to plot trends.")

    st.markdown("##### Session Evaluation Log")
    if tracker.history:
        log_rows = [
            {
                "Query #": f"Q{len(tracker.history) - i}",
                "Query": h.get("query", ""),
                "Composite": f"{h.get('ragas_score', 0):.1f}/100",
                "Tier": h.get("quality_tier", ""),
                "Faithfulness (proxy)": f"{h.get('faithfulness', 0) * 100:.1f}%",
                "High-Overlap Claims": f"{h.get('verified_claims', 0)} / {h.get('total_claims', 0)}",
            }
            for i, h in enumerate(reversed(tracker.history))
        ]
        st.dataframe(pd.DataFrame(log_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No queries evaluated in this session yet.")


# ═════════════════════════════════════════════════════════════
# TAB 4: Health
# ═════════════════════════════════════════════════════════════
with tab_health:
    st.markdown("### System Health and Metrics")
    st.caption("Runtime operation counts, error rate, uptime, and average latencies.")

    health_stat = metrics.get_health()
    ragas_stat = st.session_state.ragas_tracker.get_summary()

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Status", health_stat["status"].upper())
    mc2.metric("Total Operations", health_stat["total_requests"])
    mc3.metric("Uptime", f"{health_stat['uptime_seconds']}s")
    mc4.metric("Error Rate", f"{health_stat['error_rate_pct']}%")

    rm1, rm2, rm3, rm4 = st.columns(4)
    rm1.metric(
        "Session Eval Avg",
        f"{ragas_stat['avg_ragas_score']}/100",
        f"{ragas_stat['count']} evaluated",
        delta_color="off",
    )
    rm2.metric("Faithfulness (proxy)", f"{ragas_stat['avg_faithfulness']}%")
    rm3.metric("Context Precision (proxy)", f"{ragas_stat['avg_context_precision']}%")
    rm4.metric("High-Faithfulness Share (>=85%)", f"{ragas_stat['high_faithfulness_rate']}%")

    st.markdown("#### Operation Latency Summary")
    op_summaries = metrics.get_op_summary()
    if op_summaries:
        summary_rows = [
            {"Operation": k, "Calls": v["count"], "Avg Latency (ms)": v["avg_ms"], "Errors": v["errors"]}
            for k, v in op_summaries.items()
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No operations recorded in this session yet.")
