"""
core/evaluation — Heuristic paper analytics and RAGAS-style proxy evaluation.
"""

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
from core.evaluation.ragas_eval import (
    RAGASEvaluator,
    compute_answer_relevance,
    compute_context_precision,
    compute_context_recall,
    compute_faithfulness,
    evaluate_rag_response,
    ragas_tracker,
)

__all__ = [
    "analyze_paper_bias",
    "compute_paper_stance",
    "compute_paper_trajectory",
    "extract_paper_section_breakdown",
    "extract_top_concepts",
    "compute_corpus_comparison",
    "compute_similarity_matrix",
    "analyze_inquiry_semantic_alignment",
    "RAGASEvaluator",
    "ragas_tracker",
    "compute_faithfulness",
    "compute_answer_relevance",
    "compute_context_precision",
    "compute_context_recall",
    "evaluate_rag_response",
]
