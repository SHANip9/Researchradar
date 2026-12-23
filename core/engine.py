"""
core/engine.py — Unified Facade for Research RAG Ingestion & Retrieval.

Delegates to specialized subpackages (infra, ingestion, rag) and keeps the
BM25 cache synchronized on writes, deletions, and resets.
"""

from core.config import (
    CHROMA_DB_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_MAX_TOKENS,
    PROJECT_ROOT,
    RRF_K,
)
from core.infra.logger import get_logger, timed
from core.infra.metrics import metrics
from core.ingestion.embedder import embed_query, embed_texts, get_embed_model
from core.ingestion.pdf_processor import (
    KNOWN_SECTIONS,
    chunk_document,
    detect_section as detect_section_for_page,
    extract_pdf,
)
from core.ingestion.vector_store import (
    clear_all as _clear_all_vectors,
    delete_by_paper as _delete_by_paper,
    get_all_chunks,
    get_collection,
    get_indexed_papers,
    upsert_chunks,
)
from core.rag.llm_handler import generate_llm_response
from core.rag.reranker import rerank_candidates
from core.rag.retriever import clear_bm25_cache, hybrid_search

log = get_logger("engine")


@timed
def ingest_paper(pdf_path: str, paper_name: str, metadata: dict | None = None) -> int:
    """Full ingestion pipeline: PDF extraction -> chunking -> embedding -> ChromaDB."""
    pages = extract_pdf(pdf_path)
    if not pages:
        raise ValueError(f"Could not extract readable text from '{paper_name}'.")

    chunks = chunk_document(pages, paper_name, metadata)
    if not chunks:
        raise ValueError(f"No content chunks generated for '{paper_name}'.")

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    metadatas = [{
        "paper_name": c["paper_name"],
        "paper_title": c["paper_title"],
        "author_org": c["author_org"],
        "category": c["category"],
        "page": c["page"],
        "section": c["section"],
    } for c in chunks]

    # Build chunks & embeddings first, then remove stale chunks for this paper
    # so re-uploading a shorter or edited version never leaves orphaned chunks.
    _delete_by_paper(paper_name)
    upsert_chunks(
        ids=[c["id"] for c in chunks],
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings.tolist(),
    )

    clear_bm25_cache()
    log.info("Successfully ingested paper '%s' (%d chunks)", paper_name, len(chunks))
    return len(chunks)


def delete_paper(paper_name: str) -> None:
    """Deletes a paper from ChromaDB and clears the BM25 index cache."""
    _delete_by_paper(paper_name)
    clear_bm25_cache()


def clear_database() -> None:
    """Removes all papers from ChromaDB and clears the BM25 index cache."""
    _clear_all_vectors()
    clear_bm25_cache()
