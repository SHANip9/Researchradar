"""
core/__init__.py — ResearchRadar Modular Intelligence Package.

Subpackages:
  - config: Centralized configuration and Gemini API key helper
  - engine: High-level ingestion and database management facade
  - ui: Minimal dark-theme Streamlit stylesheet
  - infra: Structured logging, metrics, and input/PDF security
  - ingestion: pdfplumber extraction, chunking, MiniLM embeddings, ChromaDB
  - rag: Hybrid Dense + BM25 + RRF retrieval, cross-encoder re-ranking, Gemini LLM
  - agents: Role-prompted agents and slash-command query router
  - evaluation: Heuristic paper analytics and RAGAS-style proxy metrics
"""

from core.agents import parse_and_route_query
from core.engine import (
    clear_database,
    delete_paper,
    generate_llm_response,
    get_all_chunks,
    get_indexed_papers,
    hybrid_search,
    ingest_paper,
)
from core.infra import (
    get_logger,
    metrics,
    sanitize_filename,
    sanitize_user_input,
    validate_pdf_upload,
)

__all__ = [
    "ingest_paper",
    "get_indexed_papers",
    "get_all_chunks",
    "hybrid_search",
    "generate_llm_response",
    "delete_paper",
    "clear_database",
    "parse_and_route_query",
    "validate_pdf_upload",
    "sanitize_user_input",
    "sanitize_filename",
    "metrics",
    "get_logger",
]
