"""
core/pdf_processor.py — PDF Text Extraction & Semantic Chunking.

Handles the first stage of the indexing pipeline:
  1. Page-by-page text extraction via pdfplumber (with MAX_PDF_PAGES enforcement).
     Note: Reading order in multi-column layouts is not guaranteed.
  2. Heuristic per-page academic section header detection (Abstract -> References).
  3. Paragraph-aware sliding-window chunking with overlap between consecutive chunks.
"""

import hashlib
import re

import pdfplumber

from core.config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_PDF_PAGES
from core.infra.logger import get_logger, timed
from core.infra.security import validate_pdf_page_count

log = get_logger("pdf_processor")

# ─── Section Detection ────────────────────────────────────────
KNOWN_SECTIONS: list[str] = [
    "Abstract", "Introduction", "Background", "Related Work",
    "Methodology", "Methods", "System Architecture", "Approach",
    "Experiments", "Evaluation", "Discussion", "Results",
    "Limitations", "Conclusion", "Future Work", "References",
]

_SECTION_PATTERN = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?(" + "|".join(KNOWN_SECTIONS) + r")\b",
    re.IGNORECASE | re.MULTILINE,
)


def detect_section(page_text: str, current_section: str = "Overview") -> str:
    """Detects academic section headers within a page's text (heuristic, per page).

    Args:
        page_text: Raw text of a single PDF page.
        current_section: The section label carried over from the previous page.

    Returns:
        The detected section name, or *current_section* if none found.
    """
    match = _SECTION_PATTERN.search(page_text)
    return match.group(1).strip().title() if match else current_section


# ─── Text Extraction ─────────────────────────────────────────
@timed
def extract_pdf(pdf_path: str) -> dict[int, str]:
    """Extracts text page-by-page from a PDF file.

    Enforces ``MAX_PDF_PAGES`` before iterating over pages.

    Args:
        pdf_path: Filesystem path to the PDF.

    Returns:
        A dict mapping 1-based page numbers to their extracted text.

    Raises:
        ValidationError: If the PDF exceeds ``MAX_PDF_PAGES``.
    """
    pages: dict[int, str] = {}
    with pdfplumber.open(pdf_path) as pdf:
        page_count = len(pdf.pages)
        validate_pdf_page_count(page_count)
        for i, page in enumerate(pdf.pages):
            try:
                text = page.extract_text()
                if text and text.strip():
                    pages[i + 1] = text.strip()
            except Exception as exc:
                log.warning("Failed to extract page %d: %s", i + 1, exc)
                continue
    log.info("Extracted %d/%d pages from PDF (limit=%d)", len(pages), page_count, MAX_PDF_PAGES)
    return pages


# ─── Chunking ─────────────────────────────────────────────────
def _split_into_paragraphs(text: str) -> list[str]:
    """Splits text into paragraphs with line- and sentence-level fallback."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) <= 1:
        paras = [p.strip() for p in text.split("\n") if p.strip()]
    if len(paras) <= 1 and len(text) > CHUNK_SIZE:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]
    return paras


def _get_overlap_tail(text: str, overlap_chars: int) -> str:
    """Returns up to *overlap_chars* trailing characters snapped to a word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text.strip()
    tail = text[-overlap_chars:]
    space_idx = tail.find(" ")
    if 0 < space_idx < overlap_chars // 3:
        tail = tail[space_idx + 1:]
    return tail.strip()


def _split_oversized(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Splits a single oversized paragraph using a character sliding window."""
    if len(text) <= chunk_size:
        return [text]
    step = max(1, chunk_size - min(overlap, chunk_size - 1))
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(text):
            break
        start += step
    return parts


def _make_chunk_id(paper_name: str, page: int, index: int, text: str) -> str:
    """Generates a deterministic, collision-resistant chunk ID."""
    digest = hashlib.sha256(
        f"{paper_name}_{page}_{index}_{text[:40]}".encode()
    ).hexdigest()[:16]
    return f"{paper_name}_{digest}"


@timed
def chunk_document(
    pages: dict[int, str],
    paper_name: str,
    metadata: dict | None = None,
) -> list[dict]:
    """Splits extracted pages into semantically enriched overlapping chunks.

    Uses a paragraph-aware sliding window of ``CHUNK_SIZE`` characters with
    up to ``CHUNK_OVERLAP`` characters carried over between consecutive chunks
    on the same page, preserving page numbers and heuristic section labels.
    """
    meta = metadata or {}
    chunks: list[dict] = []
    current_sec = "Introduction"
    sep = "\n\n"
    effective_overlap = min(CHUNK_OVERLAP, max(0, CHUNK_SIZE - 1))

    for page_num, text in pages.items():
        current_sec = detect_section(text, current_sec)
        paragraphs = _split_into_paragraphs(text)

        running_chunk = ""
        for p in paragraphs:
            was_split = len(p) > CHUNK_SIZE
            p_parts = _split_oversized(p, CHUNK_SIZE, effective_overlap) if was_split else [p]

            for part_idx, part in enumerate(p_parts):
                if not running_chunk:
                    running_chunk = part
                elif len(running_chunk) + len(sep) + len(part) <= CHUNK_SIZE:
                    running_chunk = running_chunk + sep + part
                else:
                    chunks.append(_build_chunk(
                        running_chunk, paper_name, meta,
                        page_num, current_sec, len(chunks),
                    ))
                    # Avoid double-overlapping consecutive slices already split with overlap
                    if was_split and part_idx > 0:
                        running_chunk = part
                    else:
                        max_ov = min(effective_overlap, CHUNK_SIZE - len(sep) - len(part))
                        if max_ov >= 20:
                            overlap_text = _get_overlap_tail(running_chunk, max_ov)
                            running_chunk = f"{overlap_text}{sep}{part}" if overlap_text else part
                        else:
                            running_chunk = part

        # Flush remaining content on this page
        if running_chunk:
            chunks.append(_build_chunk(
                running_chunk, paper_name, meta,
                page_num, current_sec, len(chunks),
            ))

    log.info(
        "Chunked '%s' into %d chunks (size=%d, overlap=%d)",
        paper_name, len(chunks), CHUNK_SIZE, effective_overlap,
    )
    return chunks


def _build_chunk(
    text: str,
    paper_name: str,
    meta: dict,
    page: int,
    section: str,
    index: int,
) -> dict:
    """Assembles a single chunk dict with all required fields."""
    return {
        "id": _make_chunk_id(paper_name, page, index, text),
        "text": text,
        "paper_name": paper_name,
        "paper_title": meta.get("title", paper_name),
        "author_org": meta.get("author_org", "Unknown"),
        "category": meta.get("category", "General"),
        "page": page,
        "section": section,
    }
