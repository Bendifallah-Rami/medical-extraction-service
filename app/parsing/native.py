"""
Native PDF extraction — STUB (Phase 1a, Dev B).

Provides the agreed-upon function signature so the endpoint is fully wired.
Dev A will replace the body with real PyMuPDF extraction logic.
"""

from app.models.schemas import ContentItem, ExtractionResult


def extract_document(file_bytes: bytes, filename: str) -> ExtractionResult:
    """
    Extract structured content from a PDF document.

    Parameters
    ----------
    file_bytes : bytes
        Raw bytes of the uploaded file.
    filename : str
        Original filename (used for format detection / logging).

    Returns
    -------
    ExtractionResult
        Structured extraction result with content items.

    Notes
    -----
    **This is a stub.** It returns hardcoded fake data so the endpoint
    works end-to-end. Dev A will implement the real logic using PyMuPDF.
    """
    return ExtractionResult(
        pages_count=1,
        extraction_method="stub",
        content=[
            ContentItem(
                type="label",
                label="Stub",
                value="This is stub data — real extraction not yet implemented.",
                confidence=1.0,
                source="stub",
            )
        ],
    )
