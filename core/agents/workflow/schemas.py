"""
core/agents/workflow/schemas.py — Constants, Defaults & Safe JSON Parsing.
"""

import json
import re
from typing import Any

VALID_INTENTS: tuple[str, ...] = (
    "MODEL_ARCHITECTURE",
    "RESEARCH_MOTIVATION",
    "METHODOLOGY",
    "TRAINING_PIPELINE",
    "INFERENCE_PIPELINE",
    "DATA_PIPELINE",
    "ALGORITHM",
    "COMPONENT",
    "EXPERIMENTAL_SETUP",
)

VALID_NODE_TYPES: frozenset[str] = frozenset({
    "input",
    "processing",
    "model",
    "fusion",
    "decision",
    "output",
    "missing",
    "problem",
    "gap",
    "objective",
    "solution",
    "result",
})

INTENT_DIAGRAM_TYPES: dict[str, str] = {
    "MODEL_ARCHITECTURE": "architecture",
    "RESEARCH_MOTIVATION": "problem_solution",
    "METHODOLOGY": "process_flowchart",
    "TRAINING_PIPELINE": "training_flowchart",
    "INFERENCE_PIPELINE": "inference_flowchart",
    "DATA_PIPELINE": "data_flow",
    "ALGORITHM": "algorithm_flowchart",
    "COMPONENT": "subarchitecture",
    "EXPERIMENTAL_SETUP": "evaluation_workflow",
}

INTENT_DISPLAY_LABELS: dict[str, str] = {
    "MODEL_ARCHITECTURE": "Model Architecture",
    "RESEARCH_MOTIVATION": "Research Motivation",
    "METHODOLOGY": "Research Methodology",
    "TRAINING_PIPELINE": "Training Pipeline",
    "INFERENCE_PIPELINE": "Inference Pipeline",
    "DATA_PIPELINE": "Data Preprocessing Pipeline",
    "ALGORITHM": "Proposed Algorithm",
    "COMPONENT": "Component Sub-Architecture",
    "EXPERIMENTAL_SETUP": "Experimental Setup",
}

INTENT_REQUIRED_SECTIONS: dict[str, list[str]] = {
    "MODEL_ARCHITECTURE": ["Methodology", "Methods", "System Architecture", "Approach"],
    "RESEARCH_MOTIVATION": ["Abstract", "Introduction", "Background", "Related Work", "Limitations", "Conclusion"],
    "METHODOLOGY": ["Abstract", "Methodology", "Methods", "System Architecture", "Approach", "Results"],
    "TRAINING_PIPELINE": ["Methodology", "Methods", "Experiments", "Approach"],
    "INFERENCE_PIPELINE": ["Methodology", "System Architecture", "Approach", "Evaluation"],
    "DATA_PIPELINE": ["Methodology", "Methods", "Experiments", "Approach"],
    "ALGORITHM": ["Methodology", "Methods", "Approach", "System Architecture"],
    "COMPONENT": ["Methodology", "System Architecture", "Approach", "Evaluation"],
    "EXPERIMENTAL_SETUP": ["Experiments", "Evaluation", "Results", "Discussion", "Limitations"],
}

FOLLOWUP_ACTIONS: tuple[str, ...] = (
    "none",
    "simplify",
    "expand",
    "explain_node",
    "filter_stage",
)

CYCLIC_ALLOWED_INTENTS: frozenset[str] = frozenset({
    "TRAINING_PIPELINE",
    "ALGORITHM",
    "METHODOLOGY",
})


def extract_json_object(raw_text: str | None) -> dict[str, Any] | None:
    """Safely extracts and parses the first JSON object from an LLM response."""
    if not raw_text:
        return None
    text = raw_text.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    # Fallback: slice from first '{' to last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None
