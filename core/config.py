"""
core/config.py — Centralized Configuration Management for ResearchRadar.

Single source of truth for all tunable parameters, paths, and environment
variables. Import from here instead of scattering os.getenv() calls.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

# ─── Paths ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DB_PATH = str(DATA_DIR / "chroma_db")
CLAIMS_DIR = DATA_DIR / "claims"
EXPORTS_DIR = DATA_DIR / "exports"

# ─── Embedding Model ──────────────────────────────────────────
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: int = 384

# ─── Chunking ─────────────────────────────────────────────────
# 1000 characters ~ 200-240 WordPiece tokens, fitting within
# all-MiniLM-L6-v2's 256-token context window.
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 150

# ─── ChromaDB ─────────────────────────────────────────────────
COLLECTION_NAME: str = "researchradar_v3"

# ─── LLM (Google Gemini API) ──────────────────────────────────
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_FALLBACK_MODELS: tuple[str, ...] = tuple(
    m.strip()
    for m in os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.8-flash,gemini-3.5-flash,gemini-3.1-flash-lite",
    ).split(",")
    if m.strip()
)
GEMINI_USE_VERTEXAI: bool = os.getenv("GEMINI_USE_VERTEXAI", "false").strip().lower() == "true"
GEMINI_TIMEOUT_MS: int = int(os.getenv("GEMINI_TIMEOUT_MS", "30000"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2500"))
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

_PLACEHOLDER_KEY_PREFIXES: tuple[str, ...] = (
    "your-gemini-api-key",
    "your_gemini_api_key",
    "aiza-your-key",
)


def has_gemini_api_key(api_key: str | None = None) -> bool:
    """Returns True if a non-placeholder Gemini API key is configured."""
    key = (os.getenv("GEMINI_API_KEY", GEMINI_API_KEY) if api_key is None else api_key).strip()
    if not key:
        return False
    return not any(key.lower().startswith(prefix) for prefix in _PLACEHOLDER_KEY_PREFIXES)


# ─── Retrieval & Re-ranking ───────────────────────────────────
# Inspired by: https://github.com/abh2050/hybrid_rag_with_bm25_reranker
ENABLE_HYBRID_SEARCH: bool = os.getenv("ENABLE_HYBRID_SEARCH", "true").lower() == "true"
ENABLE_RERANKING: bool = os.getenv("ENABLE_RERANKING", "true").lower() == "true"
CROSS_ENCODER_MODEL_NAME: str = os.getenv(
    "CROSS_ENCODER_MODEL_NAME", "cross-encoder/ms-marco-TinyBERT-L-2-v2"
)
TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "12"))
RERANK_TOP_N: int = int(os.getenv("RERANK_TOP_N", "6"))
TOP_K_PRECISE: int = int(os.getenv("TOP_K_PRECISE", "8"))
TOP_K_PER_PAPER: int = int(os.getenv("TOP_K_PER_PAPER", "3"))
RRF_K: int = 60  # Reciprocal Rank Fusion constant

# ─── Security ─────────────────────────────────────────────────
MAX_PDF_SIZE_MB: int = int(os.getenv("MAX_PDF_SIZE_MB", "50"))
MAX_PDF_PAGES: int = int(os.getenv("MAX_PDF_PAGES", "500"))
MAX_QUERY_LENGTH: int = 2000
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf"})

# ─── Application ──────────────────────────────────────────────
APP_NAME: str = "ResearchRadar"
APP_VERSION: str = "4.0.0"
DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
