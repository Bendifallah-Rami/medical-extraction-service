"""
Document type detector — app/parsing/detector.py

Determines whether an incoming file is:
  - A native PDF  (has a real extractable text layer)
  - A scanned PDF (images only, no text layer)
  - An image      (JPEG, PNG, TIFF, BMP, WEBP)

This is the FIRST step in the pipeline. Every file goes through here
before being routed to native extraction or OCR.

Detection logic
---------------
We never trust the file extension alone. We open the file and inspect
its actual content using PyMuPDF (fitz).

Thresholds (validated in research phase):
  - A page is considered "text-bearing" if it contains >= 20 non-blank characters.
  - A PDF is classified as NATIVE if:
      * The first page has >= 50 non-blank characters, OR
      * The average non-blank character count across all pages is >= 20.
  - Below these thresholds → SCANNED_PDF → routed to OCR.

Why these numbers:
  A genuine native PDF returns hundreds of characters per page.
  50 chars on page 1 is a very conservative floor that avoids false
  positives (e.g. a PDF with only a title in native text and the rest
  as images). The per-page average acts as a safety net for mixed
  multi-page documents.
"""

from __future__ import annotations

import io
import logging
from enum import Enum

import pymupdf  # PyMuPDF

from app.models.schemas import ErrorCode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Minimum non-blank characters on the first page to qualify as native PDF
FIRST_PAGE_MIN_CHARS: int = 50

# Minimum average non-blank characters per page across the full document
AVG_CHARS_PER_PAGE_MIN: int = 20

# Supported MIME types / extensions
SUPPORTED_PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}
)
SUPPORTED_EXTENSIONS: frozenset[str] = (
    SUPPORTED_PDF_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS
)


# ---------------------------------------------------------------------------
# Document type enum
# ---------------------------------------------------------------------------


class DocumentType(str, Enum):
    """Possible document types after content-based detection."""

    NATIVE_PDF = "native_pdf"
    """PDF with a real extractable text layer — route to native extractor."""

    SCANNED_PDF = "scanned_pdf"
    """PDF containing only images (no usable text layer) — route to OCR."""

    IMAGE = "image"
    """Standalone image file (JPEG, PNG, TIFF, etc.) — route to OCR."""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def is_supported_format(filename: str) -> bool:
    """
    Return True if the file extension is in the supported list.

    Parameters
    ----------
    filename : str
        Original filename from the upload (e.g. "scan_ordonnance.pdf").

    Returns
    -------
    bool
        True if the extension is supported, False otherwise.

    Notes
    -----
    This is a fast pre-check based on extension only. It does NOT open
    the file. Use it as a first gate before calling
    :func:`detect_document_type`.
    """
    ext = _get_extension(filename)
    return ext in SUPPORTED_EXTENSIONS


def validate_file_content(
    file_bytes: bytes,
    filename: str,
    *,
    request_id: str = "-",
) -> None:
    """
    Strict validation of file format and binary content security.

    1. Checks that the file extension is in the supported list
       (PDF, JPEG, PNG, TIFF, BMP, WEBP).
    2. Inspects initial bytes to reject executables, archives (e.g. OOXML docx
       masquerading as pdf/png), shell scripts, and HTML files.

    Raises
    ------
    ValueError
        With [UNSUPPORTED_FORMAT] if the file format or content is not accepted.
    """
    ext = _get_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        logger.warning(
            "Unsupported format rejected (ext='%s')",
            ext,
            extra={
                "request_id": request_id,
                "filename_extension": ext or "none",
                "error_code": ErrorCode.UNSUPPORTED_FORMAT,
            },
        )
        raise ValueError(
            f"[{ErrorCode.UNSUPPORTED_FORMAT}] "
            f"File format not supported: '{filename}'. "
            "Accepted formats: PDF, JPEG, PNG, TIFF, BMP, WEBP."
        )

    # Disguised / dangerous binary signatures check:
    # PK\x03\x04: ZIP archive / Office docx / jar
    # MZ: DOS/Windows PE executable
    # \x7fELF: Linux ELF executable
    # #!: script
    # <html / <!DOCTYPE: HTML/XML web files
    banned_signatures = (b"MZ", b"\x7fELF", b"#!/", b"<html", b"<!DOCTYPE", b"PK\x03\x04")
    if file_bytes.startswith(banned_signatures):
        logger.warning(
            "Rejected disguised or executable file content (filename='%s', ext='%s')",
            filename,
            ext,
            extra={
                "request_id": request_id,
                "filename_extension": ext,
                "error_code": ErrorCode.UNSUPPORTED_FORMAT,
            },
        )
        raise ValueError(
            f"[{ErrorCode.UNSUPPORTED_FORMAT}] "
            f"File content signature is not allowed for '{filename}'. "
            "Accepted formats: PDF, JPEG, PNG, TIFF, BMP, WEBP."
        )


def detect_document_type(
    file_bytes: bytes,
    filename: str,
    *,
    request_id: str = "-",
) -> DocumentType:
    """
    Inspect ``file_bytes`` and return the detected :class:`DocumentType`.

    Parameters
    ----------
    file_bytes : bytes
        Raw bytes of the uploaded file.
    filename : str
        Original filename — used only for extension-based routing to
        decide whether to attempt PDF parsing.
    request_id : str, optional
        Tracing ID for structured logs. Never contains medical content.

    Returns
    -------
    DocumentType
        One of ``NATIVE_PDF``, ``SCANNED_PDF``, or ``IMAGE``.

    Raises
    ------
    ValueError
        If the file extension is not in the supported list.
    RuntimeError
        If the file bytes cannot be parsed at all (corrupted file).

    Notes
    -----
    - Image detection is extension-based (fast path).
    - PDF detection opens the file with PyMuPDF and counts real
      non-blank characters — it does NOT trust the extension alone.
    """
    ext = _get_extension(filename)

    if ext not in SUPPORTED_EXTENSIONS:
        logger.warning(
            "Unsupported format detected",
            extra={"request_id": request_id, "extension": ext},
        )
        raise ValueError(
            f"Unsupported file format '{ext}'. "
            f"Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    # Fast path: standalone image file
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        logger.info(
            "Document type detected: IMAGE",
            extra={"request_id": request_id, "extension": ext},
        )
        return DocumentType.IMAGE

    # PDF path: inspect actual text content
    doc_type = _detect_pdf_type(file_bytes, request_id=request_id)
    logger.info(
        "Document type detected: %s",
        doc_type.value,
        extra={"request_id": request_id},
    )
    return doc_type


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_extension(filename: str) -> str:
    """Return the lowercase file extension including the dot."""
    dot_index = filename.rfind(".")
    if dot_index == -1:
        return ""
    return filename[dot_index:].lower()


def _count_non_blank_chars(text: str) -> int:
    """Count characters in *text* that are not whitespace."""
    return sum(1 for ch in text if not ch.isspace())


def _detect_pdf_type(file_bytes: bytes, *, request_id: str = "-") -> DocumentType:
    """
    Open the PDF bytes with PyMuPDF and apply the text-threshold logic.

    Decision rules
    --------------
    1. Extract text from every page.
    2. If page 0 has >= FIRST_PAGE_MIN_CHARS non-blank chars → NATIVE_PDF.
    3. Else if the average non-blank chars per page >= AVG_CHARS_PER_PAGE_MIN
       → NATIVE_PDF.
    4. Otherwise → SCANNED_PDF.

    This dual-threshold approach handles:
    - Standard documents (caught by rule 2, fast)
    - Edge cases where page 1 is a cover image but the rest is native text
      (caught by rule 3)

    Parameters
    ----------
    file_bytes : bytes
        Raw PDF bytes.
    request_id : str
        Tracing ID for logs.

    Returns
    -------
    DocumentType
        ``NATIVE_PDF`` or ``SCANNED_PDF``.
    """
    try:
        pdf = pymupdf.open(stream=io.BytesIO(file_bytes), filetype="pdf")
    except Exception as exc:
        logger.error(
            "Failed to open PDF bytes: %s",
            type(exc).__name__,
            extra={"request_id": request_id},
        )
        raise RuntimeError(f"[{ErrorCode.DOCUMENT_UNREADABLE}] Could not parse PDF file — it may be corrupted.") from exc

    page_count = pdf.page_count

    if page_count == 0:
        logger.warning(
            "PDF has 0 pages — treating as SCANNED_PDF",
            extra={"request_id": request_id},
        )
        pdf.close()
        return DocumentType.SCANNED_PDF

    # --- Rule 1: first page fast-check ---
    first_page_text = pdf[0].get_text("text")
    first_page_chars = _count_non_blank_chars(first_page_text)  # type: ignore[arg-type]

    logger.debug(
        "First page non-blank chars: %d (threshold: %d)",
        first_page_chars,
        FIRST_PAGE_MIN_CHARS,
        extra={"request_id": request_id},
    )

    if first_page_chars >= FIRST_PAGE_MIN_CHARS:
        pdf.close()
        return DocumentType.NATIVE_PDF

    # --- Rule 2: average across all pages ---
    total_chars = first_page_chars
    for page_index in range(1, page_count):
        page_text = pdf[page_index].get_text("text")
        total_chars += _count_non_blank_chars(page_text)  # type: ignore[arg-type]

    pdf.close()

    average_chars = total_chars / page_count

    logger.debug(
        "Average non-blank chars per page: %.1f (threshold: %d)",
        average_chars,
        AVG_CHARS_PER_PAGE_MIN,
        extra={"request_id": request_id},
    )

    if average_chars >= AVG_CHARS_PER_PAGE_MIN:
        return DocumentType.NATIVE_PDF

    return DocumentType.SCANNED_PDF
