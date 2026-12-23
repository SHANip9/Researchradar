"""
core/ingestion — PDF extraction, chunking, local embeddings, and ChromaDB storage.
"""

from core.ingestion.embedder import embed_query, embed_texts, get_embed_model
from core.ingestion.pdf_processor import (
    KNOWN_SECTIONS,
    chunk_document,
    detect_section,
    extract_pdf,
)
from core.ingestion.vector_store import (
    clear_all,
    delete_by_paper,
    get_all_chunks,
    get_collection,
    get_indexed_papers,
    semantic_query,
    upsert_chunks,
)

__all__ = [
    "get_embed_model",
    "embed_texts",
    "embed_query",
    "KNOWN_SECTIONS",
    "extract_pdf",
    "detect_section",
    "chunk_document",
    "get_collection",
    "upsert_chunks",
    "delete_by_paper",
    "clear_all",
    "get_all_chunks",
    "get_indexed_papers",
    "semantic_query",
]
