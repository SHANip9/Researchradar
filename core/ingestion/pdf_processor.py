"""
core/ingestion/pdf_processor.py — PDF Text Extraction & Section-Aware Chunking.

Handles the first stage of the indexing pipeline:
  1. Page-by-page text extraction via pdfplumber (with MAX_PDF_PAGES enforcement).
     Note: Reading order in multi-column layouts is not guaranteed.
  2. Strict line-by-line academic heading detection (rejecting body sentences that
     merely start with words like "Results show that...").
  3. Section-boundary-aware chunking: starts a new chunk at each detected heading
     and preserves up to CHUNK_OVERLAP characters between consecutive chunks inside
     the same section.
"""

import hashlib
import re

import pdfplumber

from core.config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_PDF_PAGES
from core.infra.logger import get_logger, timed
from core.infra.security import validate_pdf_page_count

log = get_logger("pdf_processor")

# ─── Section Heading Detection (longest phrases first) ────────
KNOWN_SECTIONS: list[str] = [
    "Proposed Methodology",
    "Proposed Framework",
    "Proposed Architecture",
    "Proposed Approach",
    "Proposed Method",
    "Proposed System",
    "Proposed Model",
    "System Architecture",
    "Experimental Setup",
    "Experimental Results",
    "Data Preprocessing",
    "Problem Statement",
    "Research Gap",
    "Related Work",
    "Literature Survey",
    "Future Work",
    "Future Scope",
    "Implementation",
    "Contributions",
    "Acknowledgements",
    "Acknowledgments",
    "Methodology",
    "Introduction",
    "Architecture",
    "Experiments",
    "Evaluation",
    "Limitations",
    "Discussion",
    "Conclusion",
    "Conclusions",
    "Background",
    "References",
    "Abstract",
    "Approach",
    "Appendix",
    "Overview",
    "Methods",
    "Results",
]

_SECTION_ALTERNATIVES = "|".join(re.escape(s) for s in sorted(KNOWN_SECTIONS, key=len, reverse=True))
_HEADING_NUMBER = r"(?:(?:\d+(?:\.\d+)*\.?)|(?:[IVXLC]+\.))\s+"
# Strict heading line: optional section number + known heading + optional short suffix/colon.
# Rejects prose lines ending in '.' or '?' or long sentences (> 65 chars).
_HEADING_LINE_RE = re.compile(
    rf"^\s*(?:{_HEADING_NUMBER})?({_SECTION_ALTERNATIVES})(?:\s+(?:and|&|of)\s+[A-Za-z][A-Za-z\s\-]{{0,24}})?\s*:?\s*$",
    re.IGNORECASE,
)

# Canonical normalization map for variant spellings
_CANONICAL_SECTION_MAP: dict[str, str] = {
    "conclusions": "Conclusion",
    "acknowledgments": "Acknowledgements",
}


def detect_heading_line(line: str) -> str | None:
    """Returns canonical section name if *line* is a standalone academic heading."""
    cleaned = line.strip()
    if not cleaned or len(cleaned) > 65:
        return None
    if cleaned.endswith(".") or cleaned.endswith("?"):
        return None
    match = _HEADING_LINE_RE.match(cleaned)
    if not match:
        return None
    label = match.group(1).strip().title()
    return _CANONICAL_SECTION_MAP.get(label.lower(), label)


def detect_section(page_text: str, current_section: str = "Overview") -> str:
    """Detects the first standalone academic heading within *page_text*."""
    for line in page_text.splitlines():
        heading = detect_heading_line(line)
        if heading:
            return heading
    return current_section


# ─── Text Extraction ─────────────────────────────────────────
@timed
def extract_pdf(pdf_path: str) -> dict[int, str]:
    """Extracts text page-by-page from a PDF file.

    Enforces ``MAX_PDF_PAGES`` before iterating over pages.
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
def _split_into_segments_with_sections(
    page_text: str,
    start_section: str,
) -> tuple[list[tuple[str, str, bool]], str]:
    """Splits a page line-by-line into ``(section, text, starts_new_section)`` segments."""
    segments: list[tuple[str, str, bool]] = []
    current_sec = start_section
    buffer: list[str] = []
    pending_new_sec = False

    def _flush_buffer() -> None:
        nonlocal buffer, pending_new_sec
        if not buffer:
            return
        body = "\n".join(buffer).strip()
        if body:
            segments.append((current_sec, body, pending_new_sec))
        buffer = []
        pending_new_sec = False

    for raw_line in page_text.splitlines():
        line = raw_line.strip()
        if not line:
            _flush_buffer()
            continue
        heading = detect_heading_line(line)
        if heading:
            _flush_buffer()
            current_sec = heading
            pending_new_sec = True
            buffer.append(line)
        else:
            buffer.append(line)

    _flush_buffer()
    return segments, current_sec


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
    """Splits extracted pages into section-aligned overlapping chunks.

    Starts a new chunk at every detected standalone heading line (no overlap bleed
    across section boundaries) and keeps up to ``CHUNK_OVERLAP`` characters of
    overlap between consecutive chunks inside the same section.
    """
    meta = metadata or {}
    chunks: list[dict] = []
    current_sec = "Introduction"
    sep = "\n\n"
    effective_overlap = min(CHUNK_OVERLAP, max(0, CHUNK_SIZE - 1))

    for page_num, text in pages.items():
        segments, current_sec = _split_into_segments_with_sections(text, current_sec)
        running_chunk = ""
        running_sec = current_sec

        for seg_sec, seg_text, is_new_sec in segments:
            # Flush immediately whenever a new section heading starts
            if is_new_sec and running_chunk:
                chunks.append(_build_chunk(
                    running_chunk, paper_name, meta,
                    page_num, running_sec, len(chunks),
                ))
                running_chunk = ""

            running_sec = seg_sec
            was_split = len(seg_text) > CHUNK_SIZE
            parts = _split_oversized(seg_text, CHUNK_SIZE, effective_overlap) if was_split else [seg_text]

            for part_idx, part in enumerate(parts):
                if not running_chunk:
                    running_chunk = part
                elif len(running_chunk) + len(sep) + len(part) <= CHUNK_SIZE:
                    running_chunk = running_chunk + sep + part
                else:
                    chunks.append(_build_chunk(
                        running_chunk, paper_name, meta,
                        page_num, running_sec, len(chunks),
                    ))
                    if was_split and part_idx > 0:
                        running_chunk = part
                    else:
                        max_ov = min(effective_overlap, CHUNK_SIZE - len(sep) - len(part))
                        if max_ov >= 20:
                            overlap_text = _get_overlap_tail(running_chunk, max_ov)
                            running_chunk = f"{overlap_text}{sep}{part}" if overlap_text else part
                        else:
                            running_chunk = part

        if running_chunk:
            chunks.append(_build_chunk(
                running_chunk, paper_name, meta,
                page_num, running_sec, len(chunks),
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
