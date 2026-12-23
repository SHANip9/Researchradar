"""
core/agents/workflow/query_planner.py — Stage 3: Smart Multi-Query Decomposition.

Breaks a classified workflow intent into targeted sub-queries so components
spread across multiple pages (inputs, modules, fusion, losses, figures,
gaps, results) are all retrieved before structured extraction.
"""

from typing import Any

_INTENT_QUERIES: dict[str, list[str]] = {
    "MODEL_ARCHITECTURE": [
        "What is the proposed model and its overall architecture?",
        "What are the inputs to the proposed model?",
        "How is the input data preprocessed?",
        "What are the main modules and layers?",
        "How are features extracted?",
        "How are different components connected?",
        "Are there parallel branches or skip connections?",
        "How are intermediate features combined or fused?",
        "What is the final output of the model?",
        "What architecture figures and captions are provided?",
    ],
    "RESEARCH_MOTIVATION": [
        "What problem does this research address?",
        "Why is this problem important?",
        "What are the limitations of existing approaches?",
        "What research gap has been identified?",
        "What is the main objective of the research?",
        "What solution do the authors propose?",
        "What are the main contributions?",
        "What results do the authors report?",
    ],
    "METHODOLOGY": [
        "What is the overall proposed methodology or framework?",
        "What problem and input data does the method start with?",
        "What are the sequential and parallel stages of the pipeline?",
        "What core algorithms or modules are used?",
        "How are intermediate representations combined or ranked?",
        "What final output does the system produce?",
        "What experimental results and ablations are reported?",
        "What limitations do the authors note?",
    ],
    "TRAINING_PIPELINE": [
        "What training dataset and supervision labels are used?",
        "How is the input formatted or augmented for training?",
        "What is the forward pass and objective or loss function?",
        "Which optimizer, learning rate, batch size, and hyperparameters are used?",
        "How are parameters updated and how is convergence determined?",
        "What regularization or stopping criteria are described?",
        "What training compute or epochs are reported?",
    ],
    "INFERENCE_PIPELINE": [
        "What input is given at inference or query time?",
        "How is the input processed or encoded at runtime?",
        "What retrieval, routing, or model execution steps run during inference?",
        "What post-processing, ranking, or decoding steps occur?",
        "What final output or prediction is returned to the user?",
        "What latency or runtime constraints are reported?",
    ],
    "DATA_PIPELINE": [
        "What raw datasets or documents are used as input?",
        "What validation, filtering, or cleaning steps are applied?",
        "How is raw data parsed, tokenized, segmented, or chunked?",
        "What feature engineering, enrichment, or embedding steps are performed?",
        "How is processed data stored, indexed, or batched?",
    ],
    "ALGORITHM": [
        "What is the proposed algorithm or pseudocode?",
        "What are the algorithm inputs, initialization, and parameters?",
        "What iterative loops, conditions, or branching rules are used?",
        "What scoring, update, or stopping criterion is applied?",
        "What output and complexity does the algorithm produce?",
    ],
    "COMPONENT": [
        "What is the purpose and input of this module?",
        "What internal operations or sub-layers does this component perform?",
        "How does this component connect to upstream and downstream modules?",
        "What ablations or parameters affect this component?",
    ],
    "EXPERIMENTAL_SETUP": [
        "What datasets and benchmarks are used for evaluation?",
        "What baselines and prior methods are compared against?",
        "What evaluation metrics and protocols are defined?",
        "What ablation studies are conducted?",
        "What main quantitative results and limitations are reported?",
    ],
}


def generate_subqueries(query: str, intent_info: dict[str, Any]) -> list[str]:
    """Produces a deduplicated list of targeted retrieval subqueries."""
    intent = intent_info.get("intent", "METHODOLOGY")
    target = str(intent_info.get("target") or "").strip()
    base = list(_INTENT_QUERIES.get(intent, _INTENT_QUERIES["METHODOLOGY"]))

    subqueries: list[str] = []
    if query and query.strip():
        subqueries.append(query.strip())

    if target and target.lower() not in {"proposed method", "overall methodology", "research objective"}:
        subqueries.append(f"{target} architecture components inputs outputs")
        if intent == "COMPONENT":
            base = [f"{target}: {q}" for q in base]

    subqueries.extend(base)

    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for q in subqueries:
        norm = q.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(q.strip())
    return unique[:10]
