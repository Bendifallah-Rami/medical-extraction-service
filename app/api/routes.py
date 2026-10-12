"""
MS1 API routes — Phase 1a.

Endpoints
---------
- GET  /health            → service health check
- POST /extract           → extract from raw text (testing utility)
- POST /extract/document  → extract from uploaded PDF (multipart)
"""

import logging
import re
import uuid

from fastapi import APIRouter, Form, UploadFile

from app.api.errors import ExtractionError
from app.models.schemas import (
    ContentItem,
    DocumentResponse,
    ErrorCode,
    ExtractionResult,
)
from app.ocr.quality import detect_script_language
from app.parsing.orchestrator import extract_document
from app.parsing.ms2_mapper import map_to_ms2_format

# Maximum upload file size: 10 MB (10 Mo = 10,485,760 bytes)
MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@router.get("/health")
async def health():
    """Service health check."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# POST /extract  (raw text — kept for simple testing)
# ---------------------------------------------------------------------------

@router.post("/extract")
async def extract(text: str, request_id: str | None = None):
    """Quick extraction from raw text (useful for testing)."""
    if not request_id:
        request_id = str(uuid.uuid4())
    return DocumentResponse(
        request_id=request_id,
        pages_count=0,
        extraction_method="native",
        content=[
            ContentItem(
                type="value",
                text=text,
                page=0,
                bbox=None,
                confidence=1.0,
                source="native",
            )
        ],
    )


# ---------------------------------------------------------------------------
# POST /extract/document  (multipart file upload)
# ---------------------------------------------------------------------------

@router.post("/extract/document", response_model=dict)
async def extract_document_endpoint(
    file: UploadFile,
    request_id: str = Form(default_factory=lambda: str(uuid.uuid4())),
    mode: str = Form("auto"),
    lang: str = Form("auto"),
):
    """
    Upload a document (PDF or image) and receive structured extraction results.

    Parameters
    ----------
    file : UploadFile
        Uploaded document file (PDF, PNG, JPG, etc.).
    request_id : str
        Tracing ID (generated automatically if omitted).
    mode : str
        Extraction mode: "auto" (default), "handwritten" (routes to TrOCR HTR),
        or "printed" (standard OCR).
    lang : str
        Target script / language hint: "auto" (default), "fr", "ar", "en".
    """

    # --- Format is validated by the orchestrator ---
    filename = file.filename or ""

    # --- Read bytes & validate non-empty and max size (10 Mo) ----------------
    file_bytes = await file.read()

    logger.info(
        "Received extraction request: request_id=%s, file=%s, size=%d bytes, mode=%s, lang=%s",
        request_id,
        filename,
        len(file_bytes),
        mode,
        lang,
    )

    if len(file_bytes) == 0:
        raise ExtractionError(
            code=ErrorCode.DOCUMENT_UNREADABLE,
            message="The uploaded file is empty.",
            request_id=request_id,
            status_code=400,
        )

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ExtractionError(
            code=ErrorCode.FILE_TOO_LARGE,
            message=(
                f"File size exceeds maximum allowed limit of 10 MB "
                f"({len(file_bytes)} bytes > {MAX_FILE_SIZE_BYTES} bytes)."
            ),
            request_id=request_id,
            status_code=413,
        )

    # --- Call extraction --------------------------------------
    try:
        result: ExtractionResult = extract_document(
            file_bytes, filename, request_id=request_id, mode=mode, lang=lang
        )
    except (ValueError, RuntimeError) as exc:
        logger.exception("Extraction failed: request_id=%s, file='%s'", request_id, filename)
        error_msg = str(exc)
        
        # Try to parse the [ERROR_CODE] prefix from the exception message
        match = re.match(r"^\[([A-Z_]+)\]\s*(.*)", error_msg)
        code = ErrorCode.INTERNAL_ERROR
        message = error_msg
        status_code = 500
        
        if match:
            parsed_code = match.group(1)
            message = match.group(2)
            try:
                code = ErrorCode(parsed_code)
                # Map specific codes to HTTP status
                if code in (
                    ErrorCode.UNSUPPORTED_FORMAT, 
                    ErrorCode.DOCUMENT_UNREADABLE, 
                    ErrorCode.TEXT_NOT_FOUND,
                ):
                    status_code = 400
                elif code == ErrorCode.FILE_TOO_LARGE:
                    status_code = 413
                elif code == ErrorCode.OCR_LOW_CONFIDENCE:
                    status_code = 422
            except ValueError:
                # If the code isn't in our enum, fall back to internal error
                pass
                
        raise ExtractionError(
            code=code,
            message=message,
            request_id=request_id,
            status_code=status_code,
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error for file '%s'", filename)
        raise ExtractionError(
            code=ErrorCode.INTERNAL_ERROR,
            message=f"Extraction failed: {exc}",
            request_id=request_id,
            status_code=500,
        ) from exc

    # --- Build response ------------------------------------------------------
    # source_language: explicit lang hint wins; otherwise Arabic only when Arabic
    # letters are the majority of the extracted text (OCR noise must not flip it).
    source_lang = detect_script_language(result.content, hint=lang)

    ms2_payload = map_to_ms2_format(
        extraction_result=result,
        request_id=request_id,
        source_language=source_lang,
        target_language="en",
    )

    logger.info(
        "Extraction successful: request_id=%s, file=%s, pages=%d, blocks=%d",
        request_id,
        filename,
        result.pages_count,
        len(result.content),
    )
    
    return ms2_payload


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_extension(filename: str) -> str:
    """Return the lowercase file extension including the dot, e.g. '.pdf'."""
    dot_index = filename.rfind(".")
    if dot_index == -1:
        return ""
    return filename[dot_index:].lower()
