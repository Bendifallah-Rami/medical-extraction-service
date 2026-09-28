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
from app.parsing.orchestrator import extract_document
from app.parsing.ms2_mapper import map_to_ms2_format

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
):
    """
    Upload a PDF document and receive structured extraction results.

    - Validates file extension (must be ``.pdf`` in Phase 1a).
    - Validates file is non-empty.
    - Delegates to ``extract_document()`` (stub for now).
    - Wraps the result in the standard ``DocumentResponse`` envelope.
    """

    # --- Format is validated by the orchestrator ---
    filename = file.filename or ""

    # --- Read bytes & validate non-empty -------------------------------------
    file_bytes = await file.read()

    if len(file_bytes) == 0:
        raise ExtractionError(
            code=ErrorCode.DOCUMENT_UNREADABLE,
            message="The uploaded file is empty.",
            request_id=request_id,
            status_code=400,
        )

    # --- Call extraction --------------------------------------
    try:
        result: ExtractionResult = extract_document(
            file_bytes, filename, request_id=request_id
        )
    except (ValueError, RuntimeError) as exc:
        logger.exception("Extraction failed for file '%s'", filename)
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
                    ErrorCode.TEXT_NOT_FOUND
                ):
                    status_code = 400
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
    # On mappe le résultat brut de Rami (MS1) vers l'enveloppe MS2 
    # (qui contient aussi _metadata pour MS3)
    ms2_payload = map_to_ms2_format(
        extraction_result=result,
        request_id=request_id,
        source_language="fr",
        target_language="en",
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
