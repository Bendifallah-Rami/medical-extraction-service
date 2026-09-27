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

import pymupdf  # PyMuPDF
import pdfplumber

from app.models.schemas import ContentItem, ErrorCode, ExtractionResult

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

# ---------------------------------------------------------------------------
# Medical label detection (section 5.3)
# ---------------------------------------------------------------------------

# Common medical-document labels (French / English / Arabic transliterations).
# Used to detect short stand-alone text blocks that are field headers even when
# they do not contain a colon.  All comparisons are case-insensitive.
MEDICAL_LABEL_KEYWORDS: set[str] = {
    # --- French ---
    "nom", "prénom", "prenom", "date de naissance", "sexe", "âge", "age",
    "adresse", "téléphone", "telephone", "tel",
    "diagnostic", "diagnostique", "traitement", "posologie",
    "ordonnance", "prescription", "médecin", "medecin", "docteur",
    "patient", "numéro", "numero", "n° dossier", "n°",
    "date", "résultat", "resultat", "résultats", "resultats",
    "antécédents", "antecedents", "allergie", "allergies",
    "observation", "observations", "examen", "examens",
    "analyse", "analyses", "biologie", "radiologie",
    "groupe sanguin", "poids", "taille", "tension",
    "motif de consultation", "motif",
    # --- English ---
    "name", "first name", "last name", "date of birth", "dob", "gender",
    "address", "phone", "diagnosis", "treatment", "dosage",
    "doctor", "physician", "result", "results",
    "history", "allergy", "allergies",
    "weight", "height", "blood pressure",
}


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

    # 1. Extract tables with pdfplumber
    tables = plumb_page.find_tables()
    table_bboxes = []
    for table in tables:
        bbox = table.bbox # (x0, y0, x1, y1)
        table_bboxes.append(bbox)
        data = table.extract()
        text = "\n".join(["\t".join([str(cell) if cell else "" for cell in row]) for row in data])
        items.append(
            ContentItem(
                type="table",
                text=text.strip(),
                page=page_index,
                bbox=bbox,
                confidence=NATIVE_CONFIDENCE,
                source=EXTRACTION_METHOD,
            )
        )

    # 2. Extract text blocks with PyMuPDF
    page_dict: dict[str, Any] = page.get_text("dict")  # type: ignore[assignment]
    blocks: list[dict[str, Any]] = page_dict.get("blocks", [])

    for block_index, block in enumerate(blocks):
        if block.get("type") != PYMUPDF_TEXT_BLOCK_TYPE:
            continue

        bbox = block.get("bbox", (0.0, 0.0, 0.0, 0.0))
        
        # Skip blocks that overlap with tables
        overlap = False
        for t_bbox in table_bboxes:
            if (bbox[0] < t_bbox[2] and bbox[2] > t_bbox[0] and
                bbox[1] < t_bbox[3] and bbox[3] > t_bbox[1]):
                overlap = True
                break
        if overlap:
            continue

        block_text = _join_block_text(block).strip()
        if not block_text:
            continue

        if ":" in block_text:
            parts = block_text.split(":", 1)
            label_part = parts[0].strip()
            value_text = parts[1].strip()

            if label_part:
                items.append(ContentItem(
                    type="label",
                    text=label_part + ":",
                    page=page_index,
                    bbox=bbox,
                    confidence=NATIVE_CONFIDENCE,
                    source=EXTRACTION_METHOD,
                ))
            if value_text:
                items.append(ContentItem(
                    type="value",
                    text=value_text,
                    page=page_index,
                    bbox=bbox,
                    confidence=NATIVE_CONFIDENCE,
                    source=EXTRACTION_METHOD,
                ))
        else:
            ctype = "label" if _is_label_candidate(block_text) else "value"
            items.append(ContentItem(
                type=ctype,
                text=block_text,
                page=page_index,
                bbox=bbox,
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


def _is_label_candidate(text: str) -> bool:
    """
    Determine whether a text block is likely a field label (header).

    Heuristics applied (in order):
      1. Exact match against MEDICAL_LABEL_KEYWORDS (case-insensitive).
      2. Short text (< 40 chars) that is ALL-CAPS — common for section headers.
      3. Text that ends with a colon (already handled upstream, but fallback).

    Parameters
    ----------
    text : str
        Stripped text of a block.

    Returns
    -------
    bool
        True if the text looks like a field label.
    """
    normalized = text.lower().strip().rstrip(":")
    if normalized in MEDICAL_LABEL_KEYWORDS:
        return True
    if len(text) < 40 and text.isupper():
        return True
    return False


def _join_block_text(block: dict[str, Any]) -> str:
    """
    Reconstruct the full text of a PyMuPDF block from its lines and spans.

    PyMuPDF text hierarchy inside a block:
        block["lines"]         → list of line dicts
        line["spans"]          → list of span dicts
        span["text"]           → the actual text string

    We join spans within a line with no separator (they are already
    contiguous), and join lines with a newline.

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
        # Join all spans in the line into a single string
        line_text = "".join(span.get("text", "") for span in line.get("spans", []))
        lines.append(line_text)

    # Join lines with newline to preserve paragraph structure
    return "\n".join(lines)
