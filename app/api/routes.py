"""
MS1 API routes — Phase 1a.

Endpoints
---------
- GET  /health            → service health check
- POST /extract           → extract from raw text (testing utility)
- POST /extract/document  → extract from uploaded PDF (multipart)
"""

import logging
import uuid

from fastapi import APIRouter, Form, UploadFile

from app.api.errors import ExtractionError
from app.models.schemas import (
    ContentItem,
    DocumentResponse,
    ErrorCode,
    ExtractionResult,
)
from app.parsing.native import extract_document

logger = logging.getLogger(__name__)

router = APIRouter()

# Extensions accepted in Phase 1a (PDF only; images added in Phase 1b)
ALLOWED_EXTENSIONS: set[str] = {".pdf"}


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
                type="label",
                label="Text",
                value=text,
                confidence=1.0,
                source="native",
            )
        ],
    )


# ---------------------------------------------------------------------------
# POST /extract/document  (multipart file upload)
# ---------------------------------------------------------------------------

@router.post("/extract/document", response_model=DocumentResponse)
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

    # --- Validate extension ---------------------------------------------------
    filename = file.filename or ""
    suffix = _get_extension(filename)

    if suffix not in ALLOWED_EXTENSIONS:
        raise ExtractionError(
            code=ErrorCode.UNSUPPORTED_FORMAT,
            message=(
                f"File format '{suffix}' is not supported. "
                f"Accepted formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            ),
            request_id=request_id,
            status_code=400,
        )

    # --- Read bytes & validate non-empty -------------------------------------
    file_bytes = await file.read()

    if len(file_bytes) == 0:
        raise ExtractionError(
            code=ErrorCode.DOCUMENT_UNREADABLE,
            message="The uploaded file is empty.",
            request_id=request_id,
            status_code=400,
        )

    # --- Call extraction (stub for now) --------------------------------------
    try:
        result: ExtractionResult = extract_document(file_bytes, filename)
    except Exception as exc:
        logger.exception("Extraction failed for file '%s'", filename)
        raise ExtractionError(
            code=ErrorCode.INTERNAL_ERROR,
            message=f"Extraction failed: {exc}",
            request_id=request_id,
            status_code=500,
        ) from exc

    # --- Build response ------------------------------------------------------
    return DocumentResponse(
        request_id=request_id,
        pages_count=result.pages_count,
        extraction_method=result.extraction_method,
        content=result.content,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_extension(filename: str) -> str:
    """Return the lowercase file extension including the dot, e.g. '.pdf'."""
    dot_index = filename.rfind(".")
    if dot_index == -1:
        return ""
    return filename[dot_index:].lower()
