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
from app.ocr.extractor import extract_ocr, EXTRACTION_METHOD_TROCR
from app.ocr.preprocessor import preprocess, pil_to_cv2, preprocess_htr
from app.ocr.quality import needs_handwriting_pass, quality_score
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
    mode: str = "auto",
    lang: str = "auto",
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
    mode : str, optional
        Extraction mode: "auto" (default), "handwritten" (routes to TrOCR HTR),
        or "printed" (standard OCR).
    lang : str, optional
        Target script / language: "auto" (default), "fr", "ar", "en".

    Returns
    -------
    ExtractionResult
        Structured extraction result. Always the same schema regardless
        of the document type or extraction path used.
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
        "Document classified as: %s (mode=%s, lang=%s)",
        doc_type.value,
        mode,
        lang,
        extra={"request_id": request_id},
    )

    # --- Step 3: Route to appropriate extractor ---
    if mode == "handwritten":
        logger.info(
            "Explicit handwritten mode requested — routing to TrOCR HTR path (lang=%s)",
            lang,
            extra={"request_id": request_id},
        )
        if doc_type == DocumentType.IMAGE:
            result = _extract_image_path(
                file_bytes, filename, request_id=request_id, mode="handwritten", lang=lang
            )
        else:
            result = _extract_scanned_pdf_path(
                file_bytes, filename, request_id=request_id, mode="handwritten", lang=lang
            )
    elif doc_type == DocumentType.NATIVE_PDF:
        result = _extract_native_path(file_bytes, filename, request_id=request_id)

    elif doc_type == DocumentType.IMAGE:
        result = _extract_image_path(
            file_bytes, filename, request_id=request_id, mode=mode, lang=lang
        )

    else:  # DocumentType.SCANNED_PDF
        result = _extract_scanned_pdf_path(
            file_bytes, filename, request_id=request_id, mode=mode, lang=lang
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000

    logger.info(
        "Pipeline complete: doc_type=%s, mode=%s, pages=%d, blocks=%d, %.1f ms",
        doc_type.value,
        mode,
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
    mode: str = "auto",
    lang: str = "auto",
) -> ExtractionResult:
    """
    Route for IMAGE documents (JPEG, PNG, TIFF, etc.).

    Steps:
      1. Open the image with Pillow
      2. Convert to OpenCV numpy array
      3. Run the preprocessing pipeline (preprocess or preprocess_htr)
      4. Run OCR extraction (with mode and lang routing)
    """
    from PIL import Image

    logger.info(
        "Routing to image OCR extraction (mode=%s, lang=%s)",
        mode,
        lang,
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
            f"[{ErrorCode.DOCUMENT_UNREADABLE}] Could not open image file — it may be corrupted."
        ) from exc

    # Convert PIL → OpenCV numpy array
    cv2_image = pil_to_cv2(pil_image)

    # Try to read DPI from image metadata (JPEG/TIFF often have this)
    dpi_info = pil_image.info.get("dpi", None)
    source_dpi = int(dpi_info[0]) if dpi_info else 72  # default to 72 if unknown

    # Preprocess the image: use HTR pipeline (preserves ink gradients) if handwritten
    if mode == "handwritten":
        preprocessed = preprocess_htr(cv2_image, source_dpi=source_dpi, request_id=request_id)
        return extract_ocr(preprocessed, filename, request_id=request_id, mode="handwritten", lang=lang)

    # Standard / Printed OCR pass
    preprocessed = preprocess(cv2_image, source_dpi=source_dpi, request_id=request_id)
    try:
        result = extract_ocr(preprocessed, filename, request_id=request_id, mode=mode, lang=lang)
    except (ValueError, RuntimeError) as exc:
        if mode == "auto":
            logger.info(
                "Auto mode: printed OCR failed (%s) — attempting TrOCR HTR pass",
                exc,
                extra={"request_id": request_id},
            )
            htr_preprocessed = preprocess_htr(cv2_image, source_dpi=source_dpi, request_id=request_id)
            return extract_ocr(
                htr_preprocessed,
                filename,
                request_id=request_id,
                mode="handwritten",
                lang=lang,
            )
        raise

    # In "auto" mode: if printed OCR produced low confidence or low plausibility text
    # (typical when handwriting is run through standard binarized OCR), re-run
    # using the specialized HTR pipeline (preprocess_htr + TrOCR) and select the superior result.
    if (
        mode == "auto"
        and result.extraction_method != EXTRACTION_METHOD_TROCR
        and needs_handwriting_pass(result.content)
    ):
        logger.info(
            "Auto mode: printed OCR quality indicates handwriting or degradation — running TrOCR HTR pass",
            extra={"request_id": request_id},
        )
        try:
            htr_preprocessed = preprocess_htr(cv2_image, source_dpi=source_dpi, request_id=request_id)
            htr_result = extract_ocr(
                htr_preprocessed,
                filename,
                request_id=request_id,
                mode="handwritten",
                lang=lang,
            )
            if quality_score(htr_result.content) >= quality_score(result.content):
                logger.info(
                    "Auto mode: TrOCR HTR result selected (score: %.3f vs %.3f)",
                    quality_score(htr_result.content),
                    quality_score(result.content),
                    extra={"request_id": request_id},
                )
                result = htr_result
        except Exception as exc:
            logger.warning(
                "TrOCR HTR pass in auto mode encountered error: %s; keeping initial result",
                exc,
                extra={"request_id": request_id},
            )

    return result


def _extract_scanned_pdf_path(
    file_bytes: bytes,
    filename: str,
    *,
    request_id: str = "-",
    mode: str = "auto",
    lang: str = "auto",
) -> ExtractionResult:
    """
    Route for SCANNED_PDF documents (and multi-page handwritten PDFs).
    """
    logger.info(
        "Routing to scanned PDF OCR extraction (mode=%s, lang=%s)",
        mode,
        lang,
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
            mode=mode,
            lang=lang,
        )
        # Set the correct page number for traceability
        for item in page_items:
            item.page = page_index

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

    method = "ocr_trocr" if mode == "handwritten" else "ocr"
    return ExtractionResult(
        pages_count=pages_count,
        extraction_method=method,
        content=all_items,
    )


def _process_pdf_page(
    pdf: pymupdf.Document,
    page_index: int,
    filename: str,
    *,
    request_id: str = "-",
    mode: str = "auto",
    lang: str = "auto",
) -> list[ContentItem]:
    """
    Render a single PDF page to an image and run OCR on it.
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

    # Preprocess the page image: use HTR pipeline if handwritten
    if mode == "handwritten":
        preprocessed = preprocess_htr(
            bgr_array,
            source_dpi=PDF_RENDER_DPI,
            request_id=request_id,
        )
    else:
        preprocessed = preprocess(
            bgr_array,
            source_dpi=PDF_RENDER_DPI,
            request_id=request_id,
        )

    # Run OCR — silently skip pages that produce no text
    try:
        page_result = extract_ocr(preprocessed, filename, request_id=request_id, mode=mode, lang=lang)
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

