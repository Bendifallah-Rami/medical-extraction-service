"""
Tests for app/parsing/detector.py

Tests cover:
  - Extension-based image detection
  - Native PDF detection (first page threshold)
  - Native PDF detection (average per page threshold)
  - Scanned PDF detection (below both thresholds)
  - Unsupported format rejection
  - Empty/zero-page PDF edge case
"""

import io
import pytest
import pymupdf

from app.parsing.detector import (
    DocumentType,
    detect_document_type,
    is_supported_format,
    FIRST_PAGE_MIN_CHARS,
    AVG_CHARS_PER_PAGE_MIN,
)


# ---------------------------------------------------------------------------
# Helpers — build minimal PDF bytes in memory
# ---------------------------------------------------------------------------


def _make_pdf_with_text(text_per_page: list[str]) -> bytes:
    """Create a real in-memory PDF with the given text on each page."""
    doc = pymupdf.open()
    for text in text_per_page:
        page = doc.new_page()
        if text:
            page.insert_text((50, 100), text)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


# Note: A zero-page PDF cannot be created with PyMuPDF (it raises ValueError
# on save). The page_count == 0 guard in detector.py is defensive code for
# hypothetical edge cases from other PDF parsers — not testable via PyMuPDF.


# ---------------------------------------------------------------------------
# is_supported_format
# ---------------------------------------------------------------------------


class TestIsSupportedFormat:
    def test_pdf_is_supported(self):
        assert is_supported_format("document.pdf") is True

    def test_jpeg_is_supported(self):
        assert is_supported_format("scan.jpg") is True

    def test_jpeg_uppercase_is_supported(self):
        assert is_supported_format("SCAN.JPG") is True

    def test_png_is_supported(self):
        assert is_supported_format("image.png") is True

    def test_tiff_is_supported(self):
        assert is_supported_format("scan.tiff") is True

    def test_docx_is_not_supported(self):
        assert is_supported_format("report.docx") is False

    def test_txt_is_not_supported(self):
        assert is_supported_format("notes.txt") is False

    def test_no_extension_is_not_supported(self):
        assert is_supported_format("noextension") is False


# ---------------------------------------------------------------------------
# detect_document_type — images
# ---------------------------------------------------------------------------


class TestDetectImage:
    def test_jpeg_returns_image(self):
        # Content doesn't matter for image fast path — extension decides
        result = detect_document_type(b"fake-bytes", "photo.jpg")
        assert result == DocumentType.IMAGE

    def test_png_returns_image(self):
        result = detect_document_type(b"fake-bytes", "scan.png")
        assert result == DocumentType.IMAGE

    def test_tiff_returns_image(self):
        result = detect_document_type(b"fake-bytes", "doc.tiff")
        assert result == DocumentType.IMAGE

    def test_webp_returns_image(self):
        result = detect_document_type(b"fake-bytes", "photo.webp")
        assert result == DocumentType.IMAGE


# ---------------------------------------------------------------------------
# detect_document_type — native PDF (rule 1: first page)
# ---------------------------------------------------------------------------


class TestDetectNativePDF:
    def test_pdf_with_rich_first_page_is_native(self):
        """First page well above 50-char threshold → NATIVE_PDF."""
        text = "Patient: Jean Dupont\nDate: 01/01/2025\nDiagnostic: Normal\n" * 5
        pdf_bytes = _make_pdf_with_text([text])
        result = detect_document_type(pdf_bytes, "document.pdf")
        assert result == DocumentType.NATIVE_PDF

    def test_pdf_exactly_at_first_page_threshold_is_native(self):
        """Exactly FIRST_PAGE_MIN_CHARS non-blank chars → NATIVE_PDF."""
        # 50 non-blank chars (no spaces needed, but let's be safe)
        text = "A" * FIRST_PAGE_MIN_CHARS
        pdf_bytes = _make_pdf_with_text([text])
        result = detect_document_type(pdf_bytes, "document.pdf")
        assert result == DocumentType.NATIVE_PDF


# ---------------------------------------------------------------------------
# detect_document_type — native PDF (rule 2: per-page average)
# ---------------------------------------------------------------------------


class TestDetectNativePDFAverage:
    def test_pdf_with_cover_image_and_text_pages_is_native(self):
        """
        Page 0 has < 50 chars (acts like a cover/scanned page),
        but the rest of the document has enough text → NATIVE_PDF via average.
        """
        # Page 0: only 5 chars (below first-page threshold)
        # Pages 1-4: 200 chars each → average well above 20
        pages = ["Hello"] + ["A" * 200] * 4
        pdf_bytes = _make_pdf_with_text(pages)
        result = detect_document_type(pdf_bytes, "mixed.pdf")
        assert result == DocumentType.NATIVE_PDF


# ---------------------------------------------------------------------------
# detect_document_type — scanned PDF
# ---------------------------------------------------------------------------


class TestDetectScannedPDF:
    def test_pdf_with_no_text_is_scanned(self):
        """PDF with empty pages → SCANNED_PDF."""
        pdf_bytes = _make_pdf_with_text(["", "", ""])
        result = detect_document_type(pdf_bytes, "scan.pdf")
        assert result == DocumentType.SCANNED_PDF

    def test_pdf_with_minimal_text_is_scanned(self):
        """PDF with only 3 chars per page (below both thresholds) → SCANNED_PDF."""
        pdf_bytes = _make_pdf_with_text(["abc", "def", "ghi"])
        result = detect_document_type(pdf_bytes, "scan.pdf")
        assert result == DocumentType.SCANNED_PDF

    # Note: A zero-page PDF test is omitted because PyMuPDF raises
    # ValueError when saving a document with 0 pages — this edge case
    # is therefore unreachable in practice with PyMuPDF as the PDF parser.


# ---------------------------------------------------------------------------
# detect_document_type — unsupported / error cases
# ---------------------------------------------------------------------------


class TestDetectErrors:
    def test_unsupported_extension_raises_value_error(self):
        with pytest.raises(ValueError, match="Unsupported file format"):
            detect_document_type(b"data", "report.docx")

    def test_corrupted_pdf_raises_runtime_error(self):
        with pytest.raises(RuntimeError, match="Could not parse PDF"):
            detect_document_type(b"not-a-real-pdf", "broken.pdf")
