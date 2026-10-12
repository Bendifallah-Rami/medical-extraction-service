"""
Pydantic schemas for MS1 — Phase 1a.

Defines the request/response models and the shared ExtractionResult type
that both Dev A (native extraction) and Dev B (endpoint) agree on.
"""

from enum import StrEnum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Error codes
# ---------------------------------------------------------------------------

class ErrorCode(StrEnum):
    """Standard error codes used across MS1."""

    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    DOCUMENT_UNREADABLE = "DOCUMENT_UNREADABLE"
    TEXT_NOT_FOUND = "TEXT_NOT_FOUND"
    OCR_LOW_CONFIDENCE = "OCR_LOW_CONFIDENCE"
    OCR_EXTRACTION_FAILED = "OCR_EXTRACTION_FAILED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


# ---------------------------------------------------------------------------
# Content models
# ---------------------------------------------------------------------------

class ContentItem(BaseModel):
    """A single extracted structural unit."""

    type: str = Field(..., description="Content type, e.g. 'label', 'value', 'table'")
    text: str = Field(..., description="Extracted text")
    page: int = Field(..., ge=0, description="Page index (0-based)")
    bbox: tuple[float, float, float, float] | None = Field(
        None, description="(x0, y0, x1, y1) bounding box in points"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score (0-1)"
    )
    source: str = Field(
        ..., description="Extraction method used, e.g. 'native', 'ocr'"
    )


# ---------------------------------------------------------------------------
# Shared extraction result (contract between Dev A & Dev B)
# ---------------------------------------------------------------------------

class ExtractionResult(BaseModel):
    """
    Return type of ``extract_document(file_bytes, filename)``.

    This is the **shared type** agreed during the Phase 1a sync.
    Dev A fills it with real data; Dev B consumes it in the endpoint.
    """

    pages_count: int = Field(..., ge=0, description="Number of pages in the document")
    extraction_method: str = Field(
        ..., description="Method used: 'native', 'ocr', or 'stub'"
    )
    content: list[ContentItem] = Field(
        default_factory=list, description="Extracted content items"
    )


# ---------------------------------------------------------------------------
# Response envelopes
# ---------------------------------------------------------------------------

class DocumentResponse(BaseModel):
    """Successful response envelope for ``POST /extract/document``."""

    success: bool = Field(default=True)
    request_id: str
    data_type: str = Field(default="structured")
    language: str = Field(default="fr")
    pages_count: int
    extraction_method: str
    content: list[ContentItem]


class ErrorDetail(BaseModel):
    """Nested error object inside ``ErrorResponse``."""

    code: str
    message: str


class ErrorResponse(BaseModel):
    """Standard error envelope returned on any handled failure."""

    success: bool = Field(default=False)
    request_id: str
    error: ErrorDetail
