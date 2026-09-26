"""
Pipeline orchestrator — app/orchestrator.py

Single entry point for the MS1 extraction pipeline.
This is the ONLY function Rami (Dev B) calls from the API endpoint.

Usage (from Rami's route):
    from app.parsing.orchestrator import extract_document

    result = extract_document(file_bytes, filename, request_id=request_id)
    # result is always ExtractionResult regardless of document type

Pipeline routing
----------------
The orchestrator calls the detector (Step 2) to classify the document,
then routes to the appropriate extraction path:

  NATIVE_PDF  → native_extractor.extract_native()
                Fast, always high-confidence (source="native")

  IMAGE       → preprocessor.preprocess() → ocr_extractor.extract_ocr()
                Preprocesses the image then runs OCR

  SCANNED_PDF → For each page:
                  1. Convert PDF page → image (via PyMuPDF pixmap)
                  2. preprocessor.preprocess()
                  3. ocr_extractor.extract_ocr()
                Merge all page results into a single ExtractionResult

Output contract
---------------
Always returns ExtractionResult (from app.models.schemas).
Every ContentItem carries:
  - source     : "native" | "ocr" | "ocr_easyocr"
  - confidence : 1.0 (native) or real engine score (ocr)
  - label      : "p{page}_b{block}" (native) or "pg{page}_b{block}" (ocr)

Error propagation
-----------------
This function converts lower-level exceptions into the normalized
error codes from the cahier des charges. Rami catches these and
formats them into the HTTP error envelope.

  ValueError  → TEXT_NOT_FOUND or OCR_LOW_CONFIDENCE (pass through)
  RuntimeError → OCR_EXTRACTION_FAILED (pass through)
  ValueError("Unsupported") → UNSUPPORTED_FORMAT

Medical data privacy
--------------------
No file content is logged. Only: request_id, document_type, pages_count,
block_count, total timing.
"""

from __future__ import annotations

import io
import logging
import time

import numpy as np
import pymupdf

from app.models.schemas import ContentItem, ErrorCode, ExtractionResult
from app.ocr.extractor import extract_ocr
from app.ocr.preprocessor import preprocess, pil_to_cv2
from app.parsing.detector import DocumentType, detect_document_type, is_supported_format
from app.parsing.native_extractor import extract_native

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# DPI used when rendering PDF pages to images for OCR.
# Higher = better quality but more memory and slower.
# 150 is a good balance for scanned medical documents.
PDF_RENDER_DPI: int = 150

# Zoom factor for PyMuPDF pixmap rendering.
# 150 DPI / 72 DPI (PDF base) = ~2.08
_PDF_ZOOM: float = PDF_RENDER_DPI / 72.0


# ---------------------------------------------------------------------------
# Public API — single entry point for Rami
# ---------------------------------------------------------------------------


def extract_document(
    file_bytes: bytes,
    filename: str,
    *,
    request_id: str = "-",
) -> ExtractionResult:
    """
    Extract structured content from a document file.

    This is the single entry point for the MS1 extraction pipeline.
    It detects the document type and routes to the appropriate extractor.

    Parameters
    ----------
    file_bytes : bytes
        Raw bytes of the uploaded file (PDF or image).
    filename : str
        Original filename from the upload. Used for format detection
        and logging. Never used for routing logic alone.
    request_id : str, optional
        Tracing ID propagated through all pipeline logs.
        Never contains medical content.

    Returns
    -------
    ExtractionResult
        Structured extraction result. Always the same schema regardless
        of the document type or extraction path used.

    Raises
    ------
    ValueError
        - If the file format is not supported (UNSUPPORTED_FORMAT)
        - If no text is found (TEXT_NOT_FOUND)
        - If OCR confidence is too low (OCR_LOW_CONFIDENCE)
    RuntimeError
        - If both OCR engines fail (OCR_EXTRACTION_FAILED)
        - If the file is corrupted and cannot be opened

    Notes
    -----
    Rami should wrap this call in a try/except and map exceptions
    to HTTP error responses using the error codes in the exception
    message (e.g. "[TEXT_NOT_FOUND] No text found...").
    """
    t_start = time.perf_counter()

    # --- Step 1: Format validation ---
    if not is_supported_format(filename):
        logger.warning(
            "Unsupported format rejected",
            extra={
                "request_id": request_id,
                "filename_extension": filename.rsplit(".", 1)[-1] if "." in filename else "none",
                "error_code": ErrorCode.UNSUPPORTED_FORMAT,
            },
        )
        raise ValueError(
            f"[{ErrorCode.UNSUPPORTED_FORMAT}] "
            f"File format not supported: '{filename}'. "
            "Accepted formats: PDF, JPEG, PNG, TIFF, BMP, WEBP."
        )

    # --- Step 2: Document type detection ---
    doc_type = detect_document_type(file_bytes, filename, request_id=request_id)

    logger.info(
        "Document classified as: %s",
        doc_type.value,
        extra={"request_id": request_id},
    )

    # --- Step 3: Route to appropriate extractor ---
    if doc_type == DocumentType.NATIVE_PDF:
        result = _extract_native_path(file_bytes, filename, request_id=request_id)

    elif doc_type == DocumentType.IMAGE:
        result = _extract_image_path(file_bytes, filename, request_id=request_id)

    else:  # DocumentType.SCANNED_PDF
        result = _extract_scanned_pdf_path(file_bytes, filename, request_id=request_id)

    elapsed_ms = (time.perf_counter() - t_start) * 1000

    logger.info(
        "Pipeline complete: doc_type=%s, pages=%d, blocks=%d, %.1f ms",
        doc_type.value,
        result.pages_count,
        len(result.content),
        elapsed_ms,
        extra={"request_id": request_id},
    )

    return result


# ---------------------------------------------------------------------------
# Internal routing paths
# ---------------------------------------------------------------------------


def _extract_native_path(
    file_bytes: bytes,
    filename: str,
    *,
    request_id: str = "-",
) -> ExtractionResult:
    """
    Route for NATIVE_PDF documents.

    Calls native_extractor.extract_native() directly — no preprocessing
    or OCR involved. This is always the fastest and most accurate path.

    Parameters
    ----------
    file_bytes : bytes
        Raw PDF bytes.
    filename : str
        Original filename (for logging).
    request_id : str
        Tracing ID.

    Returns
    -------
    ExtractionResult
        Extraction result with extraction_method="native".
    """
    logger.info(
        "Routing to native PDF extraction",
        extra={"request_id": request_id},
    )

    return extract_native(file_bytes, filename, request_id=request_id)


def _extract_image_path(
    file_bytes: bytes,
    filename: str,
    *,
    request_id: str = "-",
) -> ExtractionResult:
    """
    Route for IMAGE documents (JPEG, PNG, TIFF, etc.).

    Steps:
      1. Open the image with Pillow
      2. Convert to OpenCV numpy array
      3. Run the preprocessing pipeline
      4. Run OCR extraction

    Parameters
    ----------
    file_bytes : bytes
        Raw image bytes.
    filename : str
        Original filename.
    request_id : str
        Tracing ID.

    Returns
    -------
    ExtractionResult
        Extraction result with extraction_method="ocr".
    """
    from PIL import Image

    logger.info(
        "Routing to image OCR extraction",
        extra={"request_id": request_id},
    )

    # Open image with Pillow
    try:
        pil_image = Image.open(io.BytesIO(file_bytes))
        pil_image.load()  # Force full decode to catch corrupt files early
    except Exception as exc:
        logger.error(
            "Failed to open image: %s",
            type(exc).__name__,
            extra={"request_id": request_id},
        )
        raise RuntimeError(
            "Could not open image file — it may be corrupted."
        ) from exc

    # Convert PIL → OpenCV numpy array
    cv2_image = pil_to_cv2(pil_image)

    # Try to read DPI from image metadata (JPEG/TIFF often have this)
    dpi_info = pil_image.info.get("dpi", None)
    source_dpi = int(dpi_info[0]) if dpi_info else 72  # default to 72 if unknown

    # Preprocess the image
    preprocessed = preprocess(cv2_image, source_dpi=source_dpi, request_id=request_id)

    # Run OCR
    return extract_ocr(preprocessed, filename, request_id=request_id)


def _extract_scanned_pdf_path(
    file_bytes: bytes,
    filename: str,
    *,
    request_id: str = "-",
) -> ExtractionResult:
    """
    Route for SCANNED_PDF documents.

    Each PDF page is rendered to an image, preprocessed, and OCR'd
    individually. All page results are merged into a single ExtractionResult.

    Steps per page:
      1. Render page to a high-resolution pixmap (PyMuPDF)
      2. Convert pixmap → numpy array (RGB → BGR for OpenCV)
      3. Preprocess (resize, grayscale, deskew, denoise, CLAHE, binarize)
      4. Run OCR (Tesseract → EasyOCR fallback)
      5. Prefix each block's label with page number: "pg{page}_b{block}"

    Parameters
    ----------
    file_bytes : bytes
        Raw PDF bytes.
    filename : str
        Original filename.
    request_id : str
        Tracing ID.

    Returns
    -------
    ExtractionResult
        Merged extraction result. pages_count = actual PDF page count.
        extraction_method = "ocr".

    Notes
    -----
    Pages that yield no OCR results (e.g. blank pages) are skipped
    silently. If ALL pages yield no text, TEXT_NOT_FOUND is raised.
    """
    logger.info(
        "Routing to scanned PDF OCR extraction",
        extra={"request_id": request_id},
    )

    # Open the PDF with PyMuPDF
    try:
        pdf = pymupdf.open(stream=io.BytesIO(file_bytes), filetype="pdf")
    except Exception as exc:
        logger.error(
            "Failed to open scanned PDF: %s",
            type(exc).__name__,
            extra={"request_id": request_id},
        )
        raise RuntimeError("Could not open PDF file — it may be corrupted.") from exc

    pages_count = pdf.page_count
    all_items: list[ContentItem] = []

    logger.debug(
        "Scanned PDF: processing %d pages",
        pages_count,
        extra={"request_id": request_id},
    )

    for page_index in range(pages_count):
        page_items = _process_pdf_page(
            pdf=pdf,
            page_index=page_index,
            filename=filename,
            request_id=request_id,
        )
        # Prefix each block label with the page number for traceability
        # "b0" → "pg2_b0" so Rami knows which page each block came from
        for item in page_items:
            item.label = f"pg{page_index}_{item.label}"

        all_items.extend(page_items)

    pdf.close()

    # If no text was found across all pages → raise TEXT_NOT_FOUND
    if not all_items:
        logger.warning(
            "Scanned PDF: no text found across %d pages",
            pages_count,
            extra={
                "request_id": request_id,
                "error_code": ErrorCode.TEXT_NOT_FOUND,
            },
        )
        raise ValueError(
            f"[{ErrorCode.TEXT_NOT_FOUND}] "
            "No text found in any page of the scanned PDF. "
            "Document quality may be too low for OCR."
        )

    return ExtractionResult(
        pages_count=pages_count,
        extraction_method="ocr",
        content=all_items,
    )


def _process_pdf_page(
    pdf: pymupdf.Document,
    page_index: int,
    filename: str,
    *,
    request_id: str = "-",
) -> list[ContentItem]:
    """
    Render a single PDF page to an image and run OCR on it.

    Parameters
    ----------
    pdf : pymupdf.Document
        Open PyMuPDF document.
    page_index : int
        Zero-indexed page number to process.
    filename : str
        Original filename (for logging only).
    request_id : str
        Tracing ID.

    Returns
    -------
    list[ContentItem]
        OCR results for this page. Empty list if the page yields no text
        (blank page or page too degraded for OCR — silently skipped).

    Notes
    -----
    We use PyMuPDF's Matrix to set the render resolution. The zoom factor
    _PDF_ZOOM converts 72 DPI (PDF base unit) to PDF_RENDER_DPI (150 DPI).
    """
    page = pdf[page_index]

    # Render page to a pixel matrix at PDF_RENDER_DPI resolution
    # Matrix(zoom, zoom) scales both x and y axes equally
    matrix = pymupdf.Matrix(_PDF_ZOOM, _PDF_ZOOM)
    pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB)

    # Convert PyMuPDF pixmap → numpy array
    # pixmap.samples is a bytes object: rows of (R, G, B) triplets
    img_array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, 3
    )

    # PyMuPDF gives RGB — OpenCV expects BGR → swap channels
    import cv2
    bgr_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # Preprocess the page image
    # source_dpi=PDF_RENDER_DPI because we just rendered at that DPI
    preprocessed = preprocess(
        bgr_array,
        source_dpi=PDF_RENDER_DPI,
        request_id=request_id,
    )

    # Run OCR — silently skip pages that produce no text
    try:
        page_result = extract_ocr(preprocessed, filename, request_id=request_id)
        items = page_result.content
    except ValueError:
        # TEXT_NOT_FOUND or OCR_LOW_CONFIDENCE on a single page is not fatal
        # The page may be blank or purely graphical — skip it
        logger.debug(
            "Page %d: no OCR results — skipping",
            page_index,
            extra={"request_id": request_id},
        )
        items = []

    logger.debug(
        "Page %d: %d blocks extracted",
        page_index,
        len(items),
        extra={"request_id": request_id},
    )

    return items
