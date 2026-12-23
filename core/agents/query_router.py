"""
core/query_router.py — Slash Command Parsing, Follow-Up Handling & RAG Routing.

Routes user queries to role-prompted agents or default grounded Q&A:
  - /debate <user_take>: Argues the opposite stance
  - /compare <topic A vs topic B>: Contrasts topics or papers
  - /workflow <aspect>: Reconstructs workflow as Mermaid flowchart and tables
  - /summarize <paper or aspect>: Structured paper summary
  - /predict <inquiry>: Limits and 3-5 year directions
  - Default: Grounded research Q&A with paper-and-page citations

Passes conversation history to the LLM and augments short follow-up queries
with the previous user question during retrieval.
"""

import re

from core.rag.llm_handler import generate_llm_response
from core.infra.logger import get_logger
from core.agents.plugins import (
    ComparisonAgent,
    DebateAgent,
    PredictionAgent,
    SummaryAgent,
)
from core.agents.workflow import WorkflowAgent
from core.evaluation.ragas_eval import evaluate_rag_response
from core.rag.retriever import hybrid_search

log = get_logger("query_router")

_FOLLOWUP_MARKERS = re.compile(
    r"\b(it|its|they|them|their|above|previous|earlier|same|elaborate|expand|explain further)\b",
    re.IGNORECASE,
)


def _augment_followup_query(query: str, previous_query: str) -> str:
    """Combines very short or referential follow-up queries with the previous query."""
    if not previous_query or not previous_query.strip():
        return query
    words = query.split()
    is_short = len(words) <= 3
    cleaned_for_check = re.sub(r"\b(this|these|that|those)\s+papers?\b", "", query, flags=re.IGNORECASE)
    is_referential = bool(_FOLLOWUP_MARKERS.search(cleaned_for_check))
    if is_short or is_referential:
        prev_clean = re.sub(r"^/\w+\s*", "", previous_query.strip())
        if prev_clean and prev_clean.lower() not in query.lower():
            return f"{prev_clean} {query}"
    return query


def detect_mentioned_papers(query_text: str, papers_in_db: list[str]) -> list[str]:
    """Returns all indexed paper filenames mentioned in ``query_text``."""
    if not papers_in_db:
        return []

    matched: list[str] = []
    for paper in papers_in_db:
        base_name = re.sub(r"\.pdf$", "", paper, flags=re.IGNORECASE)
        simplified_base = re.sub(r"[_\-()]", " ", base_name).strip()

        if re.search(re.escape(paper), query_text, re.IGNORECASE):
            matched.append(paper)
            continue

        if base_name and re.search(re.escape(base_name), query_text, re.IGNORECASE):
            matched.append(paper)
            continue

        words = [w for w in simplified_base.split() if len(w) > 3]
        if len(words) >= 2:
            title_sample = " ".join(words[:4])
            if re.search(re.escape(title_sample), query_text, re.IGNORECASE):
                matched.append(paper)

    return matched


def detect_mentioned_paper(query_text: str, papers_in_db: list[str]) -> tuple[str | None, str]:
    """Returns the single longest-matching paper mention, or ``None`` if 0 or 2+ match."""
    matches = detect_mentioned_papers(query_text, papers_in_db)
    if len(matches) == 1:
        return matches[0], query_text
    return None, query_text


def parse_and_route_query(
    user_query: str,
    active_filter: str | None,
    papers_in_db: list[str],
    conversation_history: str = "",
    previous_query: str = "",
    cached_workflow: dict | None = None,
    eval_tracker=None,
    run_eval: bool = True,
    progress_callback=None,
) -> dict:
    """Routes a query to the appropriate agent and optionally runs proxy evaluation."""
    trimmed = user_query.strip()
    low = trimmed.lower()
    eval_query = trimmed

    mentioned_papers = detect_mentioned_papers(trimmed, papers_in_db)
    effective_paper_filter = active_filter or (mentioned_papers[0] if len(mentioned_papers) == 1 else None)

    if low.startswith("/debate") or low.startswith("/adversarial"):
        topic = re.sub(r"^/(?:debate|adversarial)\s*", "", trimmed, flags=re.IGNORECASE).strip()
        if not topic:
            topic = "The paper's claims are completely valid and generalize beyond its reported benchmarks."
        eval_query = topic
        ret_q = _augment_followup_query(topic, previous_query)
        res = DebateAgent.run(
            topic,
            target_paper=effective_paper_filter,
            conversation_history=conversation_history,
            retrieval_query=ret_q,
        )
        agent_meta = ("debate", "Debate Agent (/debate)", "agent-badge-debate")

    elif low.startswith("/compare") or low.startswith("/diff") or low.startswith("/contrast"):
        focus = re.sub(r"^/(?:compare|diff|contrast)\s*", "", trimmed, flags=re.IGNORECASE).strip()
        if not focus:
            focus = "Compare core methodologies, reported results, and trade-offs across the indexed papers."
        eval_query = focus
        ret_q = _augment_followup_query(focus, previous_query)
        compare_targets = mentioned_papers if len(mentioned_papers) >= 2 and not active_filter else None
        res = ComparisonAgent.run(
            focus,
            target_paper=effective_paper_filter,
            target_papers=compare_targets,
            conversation_history=conversation_history,
            retrieval_query=ret_q,
        )
        agent_meta = ("compare", "Comparison Agent (/compare)", "agent-badge-compare")

    elif (
        low.startswith("/workflow")
        or low.startswith("/architecture")
        or low.startswith("/pipeline")
        or low.startswith("/table")
    ):
        focus = re.sub(r"^/(?:workflow|architecture|pipeline|table)\s*", "", trimmed, flags=re.IGNORECASE).strip()
        if not focus:
            focus = "Generate the overall research methodology"
        eval_query = focus
        res = WorkflowAgent.run(
            query=focus,
            paper_id=effective_paper_filter,
            papers_in_db=papers_in_db,
            cached_workflow=cached_workflow,
            conversation_history=conversation_history,
            progress_callback=progress_callback,
        )
        agent_meta = ("workflow", "Workflow Intelligence Agent (/workflow)", "agent-badge-predict")

    elif low.startswith("/summarize") or low.startswith("/summeris") or low.startswith("/summary"):
        focus = re.sub(r"^/(?:summarize|summeris|summary)\s*", "", trimmed, flags=re.IGNORECASE).strip()
        eval_query = focus or "Summarize the methodology, results, and limitations"
        ret_q = _augment_followup_query(focus, previous_query) if focus else ""
        res = SummaryAgent.run(
            focus,
            target_paper=effective_paper_filter,
            conversation_history=conversation_history,
            retrieval_query=ret_q or None,
        )
        agent_meta = ("summary", "Summary Agent (/summarize)", "agent-badge-qa")

    elif low.startswith("/predict") or low.startswith("/future"):
        topic = re.sub(r"^/(?:predict|future)\s*", "", trimmed, flags=re.IGNORECASE).strip()
        if not topic:
            topic = "Analyze theoretical limits and plausible 3 to 5-year research directions."
        eval_query = topic
        ret_q = _augment_followup_query(topic, previous_query)
        res = PredictionAgent.run(
            topic,
            horizon="3 to 5-year horizon",
            paper_filter=effective_paper_filter,
            conversation_history=conversation_history,
            retrieval_query=ret_q,
        )
        agent_meta = ("predict", "Prediction Agent (/predict)", "agent-badge-predict")

    else:
        retrieval_query = _augment_followup_query(trimmed, previous_query)
        if retrieval_query != trimmed:
            log.info("Augmented follow-up retrieval query: '%s'", retrieval_query[:100])
        chunks = hybrid_search(retrieval_query, top_k=7, paper_filter=effective_paper_filter)
        system_prompt = """You are ResearchRadar, a strict document-grounded research assistant.
RULES:
1. Answer ONLY the specific question asked, concisely and directly — no filler or unrequested sections.
2. Use ONLY the provided context passages. Never use outside assumptions or invent facts, numbers, or citations.
3. Cite every factual claim as (Paper: Title | Page: X).
4. If the passages do not answer the question, reply: "The uploaded paper(s) do not contain information to address this question." """

        res = generate_llm_response(
            system_prompt,
            trimmed,
            chunks,
            conversation_history=conversation_history,
        )
        agent_meta = ("qa", "Grounded Research Q&A", "agent-badge-qa")

    agent_key, agent_title, badge_class = agent_meta
    routed = {
        "agent": agent_key,
        "agent_title": agent_title,
        "badge_class": badge_class,
        "content": res["content"],
        "citations": res.get("citations", []),
        "chunks": res.get("chunks", []),
        "is_fallback": res.get("is_fallback", False),
        "model": res.get("model", ""),
        "workflow_data": res.get("workflow_data"),
        "eval_query": eval_query,
        "ragas": None,
    }

    if run_eval:
        try:
            routed["ragas"] = evaluate_rag_response(
                eval_query,
                routed["content"],
                routed["chunks"],
                tracker=eval_tracker,
            )
        except Exception as exc:
            log.warning("RAGAS-style proxy evaluation error: %s", exc)

    return routed
