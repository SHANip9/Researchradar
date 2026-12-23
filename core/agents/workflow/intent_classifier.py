"""
core/agents/workflow/intent_classifier.py — Stage 2: Structured Intent Classification.

Uses Google Gemini in JSON mode as the primary classifier, with a deterministic
keyword fallback when Gemini is unavailable.
"""

import re
from typing import Any

from core.agents.workflow.prompts import INTENT_CLASSIFIER_PROMPT
from core.agents.workflow.schemas import (
    FOLLOWUP_ACTIONS,
    INTENT_DIAGRAM_TYPES,
    INTENT_REQUIRED_SECTIONS,
    VALID_INTENTS,
    extract_json_object,
)
from core.infra.logger import get_logger
from core.rag.llm_handler import call_gemini_text

log = get_logger("workflow.intent")


def _default_intent_payload(
    intent: str,
    target: str = "proposed method",
    detail_level: str = "standard",
    followup_action: str = "none",
    target_node_id: str = "",
) -> dict[str, Any]:
    if intent not in VALID_INTENTS:
        intent = "METHODOLOGY"
    if detail_level not in {"overview", "standard", "detailed"}:
        detail_level = "standard"
    if followup_action not in FOLLOWUP_ACTIONS:
        followup_action = "none"
    return {
        "intent": intent,
        "target": target,
        "detail_level": detail_level,
        "diagram_type": INTENT_DIAGRAM_TYPES[intent],
        "include_training": intent in {"TRAINING_PIPELINE", "METHODOLOGY"},
        "include_inference": intent in {"INFERENCE_PIPELINE", "MODEL_ARCHITECTURE", "METHODOLOGY"},
        "include_citations": True,
        "followup_action": followup_action,
        "target_node_id": target_node_id,
        "required_sections": list(INTENT_REQUIRED_SECTIONS[intent]),
    }


def _heuristic_classify(query: str, has_cached_workflow: bool) -> dict[str, Any]:
    """Deterministic fallback classifier used when Gemini is offline."""
    low = query.lower().strip()

    # Follow-up actions when a workflow is already cached
    if has_cached_workflow:
        node_match = re.search(r"\bexplain\s+(?:node\s+)?(n\d+)\b", low)
        if node_match:
            return _default_intent_payload(
                "COMPONENT",
                target=node_match.group(1).upper(),
                detail_level="detailed",
                followup_action="explain_node",
                target_node_id=node_match.group(1).upper(),
            )
        if any(k in low for k in ("simplify", "shorter", "high-level", "high level", "condense")):
            return _default_intent_payload(
                "METHODOLOGY",
                target="simplified workflow",
                detail_level="overview",
                followup_action="simplify",
            )
        if any(k in low for k in ("expand", "zoom into", "break down")):
            target = re.sub(r"^.*?\b(?:expand|zoom into|break down)\b\s*", "", query, flags=re.IGNORECASE).strip()
            return _default_intent_payload(
                "COMPONENT",
                target=target or "core module",
                detail_level="detailed",
                followup_action="expand",
            )
        if "only" in low and any(k in low for k in ("training", "inference", "preprocess", "data", "evaluation")):
            if "training" in low:
                return _default_intent_payload("TRAINING_PIPELINE", target="training only", followup_action="filter_stage")
            if "inference" in low or "prediction" in low:
                return _default_intent_payload("INFERENCE_PIPELINE", target="inference only", followup_action="filter_stage")
            if "data" in low or "preprocess" in low:
                return _default_intent_payload("DATA_PIPELINE", target="data pipeline only", followup_action="filter_stage")
            return _default_intent_payload("EXPERIMENTAL_SETUP", target="evaluation only", followup_action="filter_stage")

    if any(k in low for k in ("motive", "moto", "motivation", "objective", "purpose", "research gap", "problem statement", "why this paper")):
        return _default_intent_payload("RESEARCH_MOTIVATION", target="research objective", detail_level="overview")
    if any(k in low for k in ("training process", "training pipeline", "how is it trained", "loss", "optimizer", "backprop", "train")):
        return _default_intent_payload("TRAINING_PIPELINE", target="training pipeline", detail_level="detailed")
    if any(k in low for k in ("inference", "prediction pipeline", "test time", "at runtime", "how does it predict")):
        return _default_intent_payload("INFERENCE_PIPELINE", target="inference pipeline", detail_level="standard")
    if any(k in low for k in ("preprocess", "data pipeline", "data transform", "cleaning", "tokeniz", "chunk")):
        return _default_intent_payload("DATA_PIPELINE", target="data preprocessing", detail_level="standard")
    if any(k in low for k in ("algorithm", "pseudocode", "step-by-step", "decision", "loop")):
        return _default_intent_payload("ALGORITHM", target="proposed algorithm", detail_level="detailed")
    if any(k in low for k in ("experiment", "evaluation", "ablation", "benchmark", "baseline")):
        return _default_intent_payload("EXPERIMENTAL_SETUP", target="experimental setup", detail_level="standard")
    if any(k in low for k in ("simplify", "beginner", "easy", "overview")):
        return _default_intent_payload("METHODOLOGY", target="overall methodology", detail_level="overview")
    if any(k in low for k in ("detailed architecture", "component-level", "component level", "model architecture", "architecture", "layers", "modules")):
        detail = "detailed" if any(k in low for k in ("detailed", "component", "deep", "full")) else "standard"
        return _default_intent_payload("MODEL_ARCHITECTURE", target="proposed model", detail_level=detail)
    return _default_intent_payload("METHODOLOGY", target="overall research methodology", detail_level="standard")


def classify_intent(query: str, has_cached_workflow: bool = False) -> dict[str, Any]:
    """Classifies a natural-language /workflow request into a structured intent dict."""
    clean_q = (query or "").strip() or "Generate the overall research methodology"

    # Fast deterministic detection for explicit node explanation like "explain node N4"
    node_match = re.search(r"\bexplain\s+node\s+(n\d+)\b", clean_q, re.IGNORECASE)
    if has_cached_workflow and node_match:
        return _default_intent_payload(
            "COMPONENT",
            target=node_match.group(1).upper(),
            detail_level="detailed",
            followup_action="explain_node",
            target_node_id=node_match.group(1).upper(),
        )

    user_prompt = (
        f"USER /workflow REQUEST: {clean_q}\n"
        f"HAS PREVIOUS CACHED WORKFLOW: {has_cached_workflow}\n"
        "Classify the intent and return JSON only."
    )
    raw, model_used, err = call_gemini_text(
        system_prompt=INTENT_CLASSIFIER_PROMPT,
        user_prompt=user_prompt,
        response_mime_type="application/json",
        temperature=0.0,
        max_output_tokens=400,
    )
    parsed = extract_json_object(raw)
    if parsed and parsed.get("intent") in VALID_INTENTS:
        intent = parsed["intent"]
        followup = parsed.get("followup_action", "none")
        if not has_cached_workflow or followup not in FOLLOWUP_ACTIONS:
            followup = "none"
        detail = parsed.get("detail_level", "standard")
        if detail not in {"overview", "standard", "detailed"}:
            detail = "standard"
        sections = parsed.get("required_sections")
        if not isinstance(sections, list) or not sections:
            sections = list(INTENT_REQUIRED_SECTIONS[intent])
        result = {
            "intent": intent,
            "target": str(parsed.get("target") or "proposed method").strip()[:120],
            "detail_level": detail,
            "diagram_type": str(parsed.get("diagram_type") or INTENT_DIAGRAM_TYPES[intent]),
            "include_training": bool(parsed.get("include_training", intent == "TRAINING_PIPELINE")),
            "include_inference": bool(parsed.get("include_inference", intent in {"INFERENCE_PIPELINE", "MODEL_ARCHITECTURE"})),
            "include_citations": bool(parsed.get("include_citations", True)),
            "followup_action": followup,
            "target_node_id": str(parsed.get("target_node_id") or "").strip().upper(),
            "required_sections": [str(s) for s in sections[:6]],
            "classifier_source": model_used or "gemini",
        }
        log.info("Intent classified as %s (followup=%s, model=%s)", intent, followup, model_used)
        return result

    if err:
        log.debug("Falling back to heuristic intent classifier (%s)", err)
    fallback = _heuristic_classify(clean_q, has_cached_workflow)
    fallback["classifier_source"] = "heuristic"
    return fallback
