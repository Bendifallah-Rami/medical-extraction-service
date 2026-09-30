"""
Native PDF extractor — app/parsing/native_extractor.py

Extracts text, positions, reading order, and page metadata directly from
PDFs that have a real text layer (DocumentType.NATIVE_PDF).

This module is called ONLY after detector.py has confirmed the document
is a native PDF. It must never be called on scanned PDFs or images.

Extraction strategy
-------------------
We use PyMuPDF's ``get_text("dict")`` mode, which returns a full
hierarchical structure:

    Page
    └── Block  (rectangular region of text)
        └── Line  (a single line of text within a block)
            └── Span  (a run of text with uniform font/size)

Each non-empty Block is mapped to one or more ContentItems with:
  - type       : "label", "value", or "table"
  - text       : the extracted text content
  - source     : "native"  (always — no OCR involved)
  - confidence : 1.0       (always — text layer is ground truth)
  - bbox       : (x0, y0, x1, y1) bounding box in PDF points
  - page       : 0-indexed page number

Why block-level granularity?
  Blocks are PyMuPDF's natural reading units. They correspond to
  paragraphs or distinct text regions (headers, labels, values, tables).
  Line-level would be too granular; page-level would lose spatial info.

Medical data privacy
---------------------
Logs contain ONLY: request_id, document_id, page count, block count,
timing. No text content is ever logged.
"""

from __future__ import annotations

import io
import logging
import time
from typing import Any
import re
import unicodedata

import pymupdf  # PyMuPDF
import pdfplumber

from app.models.schemas import ContentItem, ErrorCode, ExtractionResult
from app.parsing.label_value_extractor import classify_block
from app.parsing.bidi_utils import reconstruct_line_text, fix_arabic_word_order
from app.parsing.table_extractor import (
    extract_tables_native,
    bbox_overlaps_any,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# PyMuPDF block type identifier for text blocks (vs image blocks = 1)
PYMUPDF_TEXT_BLOCK_TYPE: int = 0

# Confidence score for all natively extracted content — text layer is
# ground truth, confidence is always maximum.
NATIVE_CONFIDENCE: float = 1.0

# Extraction method identifier written into ExtractionResult
EXTRACTION_METHOD: str = "native"

# Re-export for backwards compatibility (tests import these from here)
from app.parsing.label_value_extractor import (  # noqa: F401
    MEDICAL_LABEL_KEYWORDS,
    is_label_candidate as _is_label_candidate,
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_native(
    file_bytes: bytes,
    filename: str,
    *,
    request_id: str = "-",
) -> ExtractionResult:
    """
    Extract structured content from a native PDF using PyMuPDF.

    Parameters
    ----------
    file_bytes : bytes
        Raw bytes of the PDF file.
    filename : str
        Original filename — used only for logging, never for routing logic.
    request_id : str, optional
        Tracing ID propagated through all log entries. Never contains
        medical content.

    Returns
    -------
    ExtractionResult
        Structured result containing all extracted text blocks with their
        positions, page numbers, and confidence metadata.

    Raises
    ------
    RuntimeError
        If the PDF cannot be opened (corrupted bytes).
    ValueError
        If the PDF yields no extractable text blocks after filtering
        (empty document — should have been caught by detector).

    Notes
    -----
    - Every ContentItem carries ``source="native"`` and
      ``confidence=1.0`` — native extraction is always high-confidence.
    - Blocks are returned in PyMuPDF's natural reading order
      (top-to-bottom, left-to-right within each page).
    - Image blocks embedded in the PDF are silently skipped — only
      text blocks are extracted.
    """
    t_start = time.perf_counter()

    logger.info(
        "Starting native extraction",
        extra={"request_id": request_id},
    )

    # --- Open the PDF ---
    pdf = _open_pdf(file_bytes, request_id=request_id)
    pages_count = pdf.page_count

    logger.debug(
        "PDF opened: %d pages",
        pages_count,
        extra={"request_id": request_id},
    )

    # --- Extract all text blocks across all pages ---
    all_items: list[ContentItem] = []

    with pdfplumber.open(io.BytesIO(file_bytes)) as plumb_pdf:
        for page_index in range(pages_count):
            page = pdf[page_index]
            plumb_page = plumb_pdf.pages[page_index]
            page_items = _extract_page_blocks(
                page=page,
                plumb_page=plumb_page,
                page_index=page_index,
                request_id=request_id,
            )
            all_items.extend(page_items)

    pdf.close()

    # --- Guard: no text found after full extraction ---
    if not all_items:
        logger.warning(
            "Native extraction produced 0 blocks — document may be empty",
            extra={
                "request_id": request_id,
                "pages_count": pages_count,
                "error_code": ErrorCode.TEXT_NOT_FOUND,
            },
        )
        raise ValueError(
            f"[{ErrorCode.TEXT_NOT_FOUND}] "
            "No extractable text found in the PDF. "
            "The document may be empty or contain only images."
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000

    logger.info(
        "Native extraction complete: %d blocks in %d pages (%.1f ms)",
        len(all_items),
        pages_count,
        elapsed_ms,
        extra={"request_id": request_id},
    )

    return ExtractionResult(
        pages_count=pages_count,
        extraction_method=EXTRACTION_METHOD,
        content=all_items,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _open_pdf(file_bytes: bytes, *, request_id: str = "-") -> pymupdf.Document:
    """
    Open PDF bytes with PyMuPDF and return the Document object.

    Parameters
    ----------
    file_bytes : bytes
        Raw PDF bytes.
    request_id : str
        Tracing ID for logs.

    Returns
    -------
    pymupdf.Document
        Opened PDF document. Caller is responsible for calling .close().

    Raises
    ------
    RuntimeError
        If PyMuPDF cannot parse the bytes (corrupted or invalid PDF).
    """
    try:
        return pymupdf.open(stream=io.BytesIO(file_bytes), filetype="pdf")
    except Exception as exc:
        logger.error(
            "Failed to open PDF: %s",
            type(exc).__name__,
            extra={"request_id": request_id},
        )
        raise RuntimeError(
            "Could not open PDF file — it may be corrupted."
        ) from exc


def _extract_page_blocks(
    page: pymupdf.Page,
    plumb_page: Any,
    page_index: int,
    *,
    request_id: str = "-",
) -> list[ContentItem]:
    items: list[ContentItem] = []

    # 1. Extract tables with pdfplumber (delegated to table_extractor)
    table_items, table_bboxes = extract_tables_native(
        plumb_page,
        page_index=page_index,
        confidence=NATIVE_CONFIDENCE,
        source=EXTRACTION_METHOD,
    )
    items.extend(table_items)

    # 2. Extract text blocks with PyMuPDF
    page_dict: dict[str, Any] = page.get_text("dict")  # type: ignore[assignment]
    blocks: list[dict[str, Any]] = page_dict.get("blocks", [])

    for block_index, block in enumerate(blocks):
        if block.get("type") != PYMUPDF_TEXT_BLOCK_TYPE:
            continue

        bbox = block.get("bbox", (0.0, 0.0, 0.0, 0.0))

        # Skip blocks that overlap with tables
        if bbox_overlaps_any(bbox, table_bboxes):
            continue

        block_text = _join_block_text(block).strip()
        if not block_text:
            continue

        # Classify the text block into label/value (delegated)
        items.extend(classify_block(
            block_text,
            bbox=bbox,
            page=page_index,
            confidence=NATIVE_CONFIDENCE,
            source=EXTRACTION_METHOD,
        ))

    logger.debug(
        "Page %d: %d text/table blocks extracted",
        page_index,
        len(items),
        extra={"request_id": request_id},
    )

    return items




def _has_rtl(text: str) -> bool:
    """Return True if text contains any RTL characters."""
    return any(unicodedata.bidirectional(ch) in ("AL", "AN", "R") for ch in text)

def _fix_rtl_text(text: str) -> str:
    """Fix reversed Arabic/Hebrew text extracted from PDFs.

    PyMuPDF extracts RTL text with characters in reversed (visual LTR) order.
    We reverse each Arabic-dominant word individually, leaving Latin text
    and numbers untouched.
    """
    return reconstruct_line_text(text)

    fixed_lines = []
    for line in text.split("\n"):
        words = line.split(" ")
        fixed_words = []
        for word in words:
            # Strip digits, punctuation, and tatweel (U+0640) to find alphabetic core
            alpha_core = re.sub(r"[\d\u0640\s\-/.,;:()\[\]]+", "", word)
            if not alpha_core:
                # Purely numeric / punctuation / tatweel word — leave as-is
                fixed_words.append(word)
                continue

            rtl_count = sum(1 for ch in alpha_core if unicodedata.bidirectional(ch) in ("AL", "R"))
            
            if rtl_count > len(alpha_core) / 2:
                fixed_words.append(word[::-1])
            else:
                fixed_words.append(word)
        fixed_lines.append(" ".join(fixed_words))
    return "\n".join(fixed_lines)


def _join_block_text(block: dict[str, Any]) -> str:
    """
    Reconstruct the full text of a PyMuPDF block from its lines and spans.

    PyMuPDF text hierarchy inside a block:
        block["lines"]         → list of line dicts
        line["spans"]          → list of span dicts
        span["text"]           → the actual text string
        span["origin"]         → (x, y) glyph origin in PDF points

    Two-step Arabic fix per line
    ----------------------------
    1. ``_fix_rtl_text()`` (character-level): reverses Arabic character runs
       that are stored in visual reversed order (Presentation-Form PDFs).
    2. ``fix_arabic_word_order()`` (word-level): reverses the token sequence
       when span x-origins increase left-to-right, which is the signature of
       Chrome / Skia PDFs that store Arabic glyphs in visual LTR order.

    Parameters
    ----------
    block : dict
        A single block dict from PyMuPDF's ``get_text("dict")`` output.

    Returns
    -------
    str
        Full reconstructed text of the block.
    """
    lines: list[str] = []

    for line in block.get("lines", []):
        spans = line.get("spans", [])
        # Collect span origins for word-order detection
        origin_xs: list[float] = [
            float(span.get("origin", (0.0, 0.0))[0]) for span in spans
        ]
        # Join all spans in the line into a single string
        line_text = "".join(span.get("text", "") for span in spans)
        # Step 1: character-level RTL fix (reversed chars within a word)
        line_text = _fix_rtl_text(line_text)
        # Step 2: word-level RTL fix (reversed word order from Chrome/Skia PDFs)
        line_text = fix_arabic_word_order(line_text, origin_xs=origin_xs)
        lines.append(line_text)

    # Join lines with newline to preserve paragraph structure
    return "\n".join(lines)
