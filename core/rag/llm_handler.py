"""
core/rag/llm_handler.py — Google Gemini Synthesis & Local Offline Fallback.

Architecture:
  Tier 1: Google Gemini API via the official `google-genai` SDK
          (default model: gemini-3.5-flash-lite, with same-provider fallback
          to gemini-3.8-flash / gemini-3.5-flash / gemini-3.1-flash-lite). Retrieved passages and recent
          conversation turns are sent to Google Gemini when a valid key is
          configured.
  Tier 2: Local Offline Fallback (zero external network calls). Returns ONLY
          the retrieved passages and their verified citations without
          performing language-model reasoning or fabricating metrics.
"""

import os
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from core.config import (
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MODEL,
    GEMINI_TIMEOUT_MS,
    GEMINI_USE_VERTEXAI,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    has_gemini_api_key,
)
from core.infra.logger import get_logger, timed
from core.infra.metrics import metrics
from core.rag.reranker import score_sentences

log = get_logger("llm_handler")

_QUERY_FILTER_STOPWORDS = {
    "what", "is", "are", "the", "and", "in", "to", "a", "for", "that", "this",
    "we", "with", "on", "as", "by", "from", "at", "which", "can", "paper",
    "explain", "me", "how", "why", "does", "tell", "about", "show", "give",
    "describe", "please", "could", "would", "should", "an", "be", "our", "you",
    "your", "they", "them", "their", "of", "it", "its", "or",
}


def _extract_relevant_snippets(
    context_chunks: list[dict],
    user_prompt: str,
    max_snippets: int = 8,
) -> list[tuple[str, int, str, str]]:
    """Selects the most relevant verbatim sentences from retrieved chunks."""
    if not context_chunks:
        return []

    sentence_meta: list[tuple[str, int, str, str]] = []
    sentence_texts: list[str] = []

    for c in context_chunks:
        title = c.get("paper_title", c.get("paper_name", "Paper"))
        page = c.get("page", 1)
        sec = c.get("section", "Section")
        raw_text = re.sub(r"\s+", " ", c.get("text", "")).strip()
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", raw_text)
            if len(s.strip()) > 25
        ]
        for s in sentences:
            sentence_texts.append(s)
            sentence_meta.append((title, page, sec, s))

    if not sentence_texts:
        fallback_items: list[tuple[str, int, str, str]] = []
        for c in context_chunks[:max_snippets]:
            title = c.get("paper_title", c.get("paper_name", "Paper"))
            page = c.get("page", 1)
            sec = c.get("section", "Section")
            snippet = re.sub(r"\s+", " ", c.get("text", "")).strip()[:400]
            if snippet:
                fallback_items.append((title, page, sec, snippet))
        return fallback_items

    try:
        scored = score_sentences(user_prompt, sentence_texts)
        if scored:
            text_to_meta: dict[str, tuple[str, int, str]] = {}
            for title, page, sec, s in sentence_meta:
                text_to_meta.setdefault(s, (title, page, sec))
            unique: list[tuple[str, int, str, str]] = []
            seen: set[str] = set()
            for _, s in scored:
                if s in text_to_meta and s not in seen:
                    seen.add(s)
                    t, p, sec = text_to_meta[s]
                    unique.append((t, p, sec, s))
                    if len(unique) >= max_snippets:
                        break
            if unique:
                return unique
    except Exception as exc:
        log.debug("Sentence scoring fallback to lexical overlap: %s", exc)

    words = re.findall(r"\b[a-zA-Z0-9]{3,20}\b", user_prompt.lower())
    key_words = {w for w in words if w not in _QUERY_FILTER_STOPWORDS} or set(words)

    scored_lex = []
    for title, page, sec, s in sentence_meta:
        s_words = set(re.findall(r"\b[a-zA-Z0-9]{3,20}\b", s.lower()))
        scored_lex.append((len(key_words.intersection(s_words)), title, page, sec, s))
    scored_lex.sort(key=lambda x: x[0], reverse=True)

    unique = []
    seen = set()
    for _, title, page, sec, s in scored_lex:
        if s not in seen:
            seen.add(s)
            unique.append((title, page, sec, s))
            if len(unique) >= max_snippets:
                break
    return unique


def _build_citations(context_chunks: list[dict]) -> list[dict]:
    """Deduplicates citation entries while preserving retrieval metadata."""
    citations: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for c in context_chunks:
        title = c.get("paper_title", c.get("paper_name", "Paper"))
        page = c.get("page", 1)
        sec = c.get("section", "General")
        key = (title, page)
        if key not in seen:
            seen.add(key)
            citations.append({
                "paper": title,
                "page": page,
                "section": sec,
                "cross_score": c.get("cross_score"),
                "rrf_score": c.get("rrf_score"),
                "confidence": c.get("confidence"),
                "reranked": c.get("reranked", False),
                "sources": c.get("sources", []),
            })
    return citations


def _format_offline_fallback(
    user_prompt: str,
    context_chunks: list[dict],
    reason: str,
) -> str:
    """Formats retrieved passages honestly when the Gemini API is unavailable.

    Does NOT perform reasoning, invent metrics, or draw synthetic diagrams.
    """
    header = (
        "**Offline Fallback Mode**\n\n"
        f"The Google Gemini API could not be used ({reason}). "
        "No language-model reasoning was performed; below are the most relevant "
        "passages retrieved directly from your indexed PDFs."
    )

    if not context_chunks:
        return f"{header}\n\nNo matching passages were found in the indexed papers."

    snippets = _extract_relevant_snippets(context_chunks, user_prompt, max_snippets=6)
    lines = [header, "", "#### Retrieved Passages"]

    for idx, (title, page, sec, snippet) in enumerate(snippets, start=1):
        lines.append(
            f"{idx}. **{title}** (Page {page}, Section: {sec})\n\n"
            f"   > {snippet}"
        )

    lines.extend(["", "#### Source Passages Used"])
    for idx, c in enumerate(context_chunks[:6], start=1):
        title = c.get("paper_title", c.get("paper_name", "Paper"))
        page = c.get("page", 1)
        sec = c.get("section", "General")
        sources = ", ".join(c.get("sources", [])) or "Hybrid"
        excerpt = re.sub(r"\s+", " ", c.get("text", "")).strip()
        if len(excerpt) > 350:
            excerpt = excerpt[:350].rsplit(" ", 1)[0] + "..."
        lines.append(
            f"- **Source {idx}:** {title} (Page {page}, {sec}, via {sources}) — \"{excerpt}\""
        )

    lines.extend([
        "",
        "*Note: Configure a valid `GEMINI_API_KEY` in `.env` to generate full answers, "
        "debates, comparisons, summaries, forecasts, or Mermaid workflow diagrams.*",
    ])
    return "\n\n".join(lines)


def _format_api_error(exc: Exception, api_key: str = "") -> str:
    """Produces a concise, safe error description without leaking secrets."""
    msg = str(exc)
    if api_key:
        msg = msg.replace(api_key, "<REDACTED>")
    low = msg.lower()
    if "503" in low or "unavailable" in low or "high demand" in low:
        return "Gemini model temporarily unavailable (high demand)"
    if "resource_exhausted" in low or "quota" in low or "429" in low:
        return "API quota or rate limit exceeded"
    if "api_key_invalid" in low or "unauthenticated" in low or "401" in low:
        return "API key authentication failed"
    if "permission_denied" in low or "403" in low:
        return "API permission denied (check GEMINI_USE_VERTEXAI and API enablement)"
    if "not_found" in low or ("model" in low and "404" in low):
        return "configured Gemini model was not found"
    if "timeout" in low or "connection" in low:
        return "network connection to Google Gemini API failed"
    return "API request failed"


def _candidate_models(primary_model: str) -> list[str]:
    """Returns deduplicated ordered list of Gemini models to try."""
    raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", ",".join(GEMINI_FALLBACK_MODELS))
    fallbacks = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
    ordered: list[str] = []
    for m in [primary_model, *fallbacks]:
        if m and m not in ordered:
            ordered.append(m)
    return ordered


def _is_auth_error(exc: Exception) -> bool:
    low = str(exc).lower()
    return "api_key_invalid" in low or "unauthenticated" in low or "401" in low


def call_gemini_text(
    system_prompt: str,
    user_prompt: str,
    *,
    response_mime_type: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> tuple[str | None, str, str | None]:
    """Calls Google Gemini with the configured fallback chain.

    Returns:
        ``(text_or_none, model_used, error_reason_or_none)``.
    """
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()
    primary_model = os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip() or GEMINI_MODEL
    use_vertexai = os.getenv("GEMINI_USE_VERTEXAI", str(GEMINI_USE_VERTEXAI)).strip().lower() == "true"

    if not has_gemini_api_key(api_key):
        return None, "", "no GEMINI_API_KEY is configured"

    client = genai.Client(
        vertexai=use_vertexai,
        api_key=api_key,
        http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
    )
    cfg_kwargs: dict = {
        "system_instruction": system_prompt,
        "max_output_tokens": max_output_tokens if max_output_tokens is not None else LLM_MAX_TOKENS,
        "temperature": temperature if temperature is not None else LLM_TEMPERATURE,
    }
    if response_mime_type:
        cfg_kwargs["response_mime_type"] = response_mime_type
    config = types.GenerateContentConfig(**cfg_kwargs)

    last_error = "API request failed"
    for model in _candidate_models(primary_model):
        t0 = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=config,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            content = (getattr(response, "text", None) or "").strip()
            if content:
                metrics.record("llm_call", elapsed_ms, success=True, model=model)
                log.info("Gemini API synthesis succeeded (%s, %.1fms)", model, elapsed_ms)
                return content, model, None
            last_error = "empty response returned by the API"
            metrics.record("llm_call", elapsed_ms, success=False, error=last_error, model=model)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            last_error = _format_api_error(exc, api_key=api_key)
            log.warning("Gemini model '%s' failed (%s).", model, last_error)
            metrics.record("llm_call", elapsed_ms, success=False, error=last_error, model=model)
            if _is_auth_error(exc):
                break

    return None, "", last_error


def stream_llm_response(
    system_prompt: str,
    user_prompt: str,
    context_chunks: list[dict],
    conversation_history: str = "",
):
    """Yields text chunks from Google Gemini streaming API, then returns metadata dict.

    If streaming fails before any text arrives or no key is configured, falls back
    cleanly to the local passage-only offline fallback text.
    """
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()
    primary_model = os.getenv("GEMINI_MODEL", GEMINI_MODEL).strip() or GEMINI_MODEL
    use_vertexai = os.getenv("GEMINI_USE_VERTEXAI", str(GEMINI_USE_VERTEXAI)).strip().lower() == "true"

    citations = _build_citations(context_chunks)
    context_lines = [
        f"[Source {idx + 1}: {c.get('paper_title', c.get('paper_name', 'Paper'))} | "
        f"Page {c.get('page', 1)} | Section: {c.get('section', 'General')}]\n{c.get('text', '')}"
        for idx, c in enumerate(context_chunks)
    ]
    full_context = "\n\n---\n\n".join(context_lines) if context_lines else "(No passages retrieved.)"
    history_block = (
        "RECENT CONVERSATION HISTORY (use only to resolve follow-up references; "
        "all factual claims must still come from the context passages below):\n"
        f"{conversation_history.strip()}\n\n"
        if conversation_history and conversation_history.strip()
        else ""
    )
    augmented_user_prompt = (
        f"{history_block}"
        f"CONTEXT FROM RESEARCH PAPERS:\n{full_context}\n\n"
        f"USER REQUEST:\n{user_prompt}\n\n"
        "INSTRUCTIONS:\n"
        "1. Answer strictly from the research context above.\n"
        "2. Cite evidence explicitly using (Paper: Title | Page: X).\n"
        "3. If the context does not contain the answer, state explicitly that the "
        "uploaded paper(s) do not contain information to address the request.\n"
        "4. Do not invent numbers, metrics, benchmarks, or citations."
    )

    if has_gemini_api_key(api_key):
        client = genai.Client(
            vertexai=use_vertexai,
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
        )
        last_error = "API request failed"
        for model in _candidate_models(primary_model):
            t0 = time.perf_counter()
            emitted_any = False
            collected: list[str] = []
            try:
                for chunk in client.models.generate_content_stream(
                    model=model,
                    contents=augmented_user_prompt,
                    config=config,
                ):
                    piece = getattr(chunk, "text", None) or ""
                    if piece:
                        emitted_any = True
                        collected.append(piece)
                        yield piece
                elapsed_ms = (time.perf_counter() - t0) * 1000
                if emitted_any:
                    metrics.record("llm_call", elapsed_ms, success=True, model=model, stream=True)
                    log.info("Gemini stream succeeded (%s, %.1fms)", model, elapsed_ms)
                    return {
                        "content": "".join(collected).strip(),
                        "citations": citations,
                        "chunks": context_chunks,
                        "is_fallback": False,
                        "model": model,
                    }
                last_error = "empty response returned by the API"
                metrics.record("llm_call", elapsed_ms, success=False, error=last_error, model=model)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                last_error = _format_api_error(exc, api_key=api_key)
                log.warning("Gemini stream '%s' failed (%s).", model, last_error)
                metrics.record("llm_call", elapsed_ms, success=False, error=last_error, model=model)
                if emitted_any:
                    return {
                        "content": "".join(collected).strip(),
                        "citations": citations,
                        "chunks": context_chunks,
                        "is_fallback": False,
                        "model": model,
                    }
                if _is_auth_error(exc):
                    break
        reason = last_error
    else:
        reason = "no GEMINI_API_KEY is configured"

    fallback_text = _format_offline_fallback(user_prompt, context_chunks, reason)
    yield fallback_text
    return {
        "content": fallback_text,
        "citations": citations,
        "chunks": context_chunks,
        "is_fallback": True,
        "model": "Offline Fallback (retrieved passages only)",
        "fallback_reason": reason,
    }


@timed
def generate_llm_response(
    system_prompt: str,
    user_prompt: str,
    context_chunks: list[dict],
    conversation_history: str = "",
) -> dict:
    """Generates a grounded response via Google Gemini or offline passage fallback.

    Args:
        system_prompt: Agent role and grounding instructions.
        user_prompt: User question or agent task prompt.
        context_chunks: Ranked passages from hybrid retrieval.
        conversation_history: Optional formatted sliding-window memory turns.

    Returns:
        Dict with keys: ``content``, ``citations``, ``chunks``, ``is_fallback``,
        ``model``, and optionally ``fallback_reason``.
    """
    citations = _build_citations(context_chunks)

    context_lines = []
    for idx, c in enumerate(context_chunks):
        title = c.get("paper_title", c.get("paper_name", "Paper"))
        page = c.get("page", 1)
        sec = c.get("section", "General")
        context_lines.append(
            f"[Source {idx + 1}: {title} | Page {page} | Section: {sec}]\n{c.get('text', '')}"
        )
    full_context = "\n\n---\n\n".join(context_lines) if context_lines else "(No passages retrieved.)"

    history_block = ""
    if conversation_history and conversation_history.strip():
        history_block = (
            "RECENT CONVERSATION HISTORY (use only to resolve follow-up references; "
            "all factual claims must still come from the context passages below):\n"
            f"{conversation_history.strip()}\n\n"
        )

    augmented_user_prompt = (
        f"{history_block}"
        f"CONTEXT FROM RESEARCH PAPERS:\n{full_context}\n\n"
        f"USER REQUEST:\n{user_prompt}\n\n"
        "INSTRUCTIONS:\n"
        "1. Answer strictly from the research context above.\n"
        "2. Cite evidence explicitly using (Paper: Title | Page: X).\n"
        "3. If the context does not contain the answer, state explicitly that the "
        "uploaded paper(s) do not contain information to address the request.\n"
        "4. Do not invent numbers, metrics, benchmarks, or citations."
    )

    # ─── Tier 1: Google Gemini API (with same-provider model fallback) ───
    content, model_used, fallback_reason = call_gemini_text(
        system_prompt=system_prompt,
        user_prompt=augmented_user_prompt,
    )
    if content:
        return {
            "content": content,
            "citations": citations,
            "chunks": context_chunks,
            "is_fallback": False,
            "model": model_used,
        }

    # ─── Tier 2: Local Offline Fallback (passages only) ───────
    reason = fallback_reason or "API request failed"
    log.info("Returning offline fallback passages (reason: %s)", reason)
    fallback_text = _format_offline_fallback(user_prompt, context_chunks, reason)
    return {
        "content": fallback_text,
        "citations": citations,
        "chunks": context_chunks,
        "is_fallback": True,
        "model": "Offline Fallback (retrieved passages only)",
        "fallback_reason": reason,
    }
