"""
Tests for app.parsing.orchestrator.py

Tests cover:
  - Unsupported format raises ValueError(UNSUPPORTED_FORMAT)
  - Native PDF is routed to native extraction
  - Image is routed to OCR extraction
  - Scanned PDF is routed to OCR extraction (page-by-page)
  - Scanned PDF with all blank pages raises ValueError(TEXT_NOT_FOUND)
  - Output is always a homogeneous ExtractionResult
  - Scanned PDF block labels are prefixed with page number
  - Corrupted image raises RuntimeError
"""

import io
import pytest
import numpy as np
import pymupdf
from unittest.mock import patch, MagicMock

from app.parsing.orchestrator import extract_document
from app.models.schemas import ContentItem, ExtractionResult
from app.parsing.detector import DocumentType


# ---------------------------------------------------------------------------
# Helpers — build test documents in memory
# ---------------------------------------------------------------------------


def _make_native_pdf(text: str = "Patient: Jean Dupont\n" * 10) -> bytes:
    """Create a native PDF with real text layer."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 100), text)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _make_blank_pdf(pages: int = 2) -> bytes:
    """Create a PDF with blank pages (no text)."""
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _make_fake_png_bytes() -> bytes:
    """Minimal valid PNG bytes (1x1 white pixel)."""
    import struct, zlib
    def chunk(name, data):
        c = name + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    sig = b'\x89PNG\r\n\x1a\n'
    ihdr = chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
    raw = b'\x00\xff\xff\xff'
    idat = chunk(b'IDAT', zlib.compress(raw))
    iend = chunk(b'IEND', b'')
    return sig + ihdr + idat + iend


def _make_content_item(label: str = "b0", confidence: float = 0.9) -> ContentItem:
    return ContentItem(
        type="text_block",
        label=label,
        value="Texte médical extrait",
        confidence=confidence,
        source="ocr",
    )


def _make_extraction_result(
    items: list[ContentItem] | None = None,
    method: str = "ocr",
) -> ExtractionResult:
    if items is None:
        items = [_make_content_item()]
    return ExtractionResult(
        pages_count=1,
        extraction_method=method,
        content=items,
    )


# ---------------------------------------------------------------------------
# Unsupported format
# ---------------------------------------------------------------------------


class TestUnsupportedFormat:

    def test_docx_raises_value_error(self):
        """Unsupported format raises ValueError with UNSUPPORTED_FORMAT."""
        with pytest.raises(ValueError, match="UNSUPPORTED_FORMAT"):
            extract_document(b"fake", "report.docx")

    def test_txt_raises_value_error(self):
        with pytest.raises(ValueError, match="UNSUPPORTED_FORMAT"):
            extract_document(b"fake", "notes.txt")

    def test_no_extension_raises_value_error(self):
        with pytest.raises(ValueError, match="UNSUPPORTED_FORMAT"):
            extract_document(b"fake", "noextension")


# ---------------------------------------------------------------------------
# Native PDF routing
# ---------------------------------------------------------------------------


class TestNativePdfRouting:

    def test_native_pdf_returns_extraction_result(self):
        """A native PDF returns ExtractionResult with method='native'."""
        pdf_bytes = _make_native_pdf()
        result = extract_document(pdf_bytes, "native.pdf")
        assert isinstance(result, ExtractionResult)
        assert result.extraction_method == "native"

    def test_native_pdf_has_content(self):
        """A native PDF with text returns non-empty content."""
        pdf_bytes = _make_native_pdf("Medical report content " * 10)
        result = extract_document(pdf_bytes, "report.pdf")
        assert len(result.content) > 0

    def test_native_pdf_source_is_native(self):
        """All blocks from a native PDF have source='native'."""
        pdf_bytes = _make_native_pdf("Test content " * 10)
        result = extract_document(pdf_bytes, "report.pdf")
        for item in result.content:
            assert item.source == "native"

    def test_native_pdf_confidence_is_one(self):
        """Native extraction always has confidence=1.0."""
        pdf_bytes = _make_native_pdf("Confidence test " * 10)
        result = extract_document(pdf_bytes, "report.pdf")
        for item in result.content:
            assert item.confidence == 1.0


# ---------------------------------------------------------------------------
# Image routing (mocked OCR)
# ---------------------------------------------------------------------------


class TestImageRouting:

    def test_png_routes_to_ocr(self):
        """
        A PNG file is routed to OCR extraction.
        We mock extract_ocr to avoid running Tesseract in this test.
        """
        mock_result = _make_extraction_result()
        png_bytes = _make_fake_png_bytes()

        with patch("app.parsing.orchestrator.extract_ocr", return_value=mock_result) as mock_ocr:
            result = extract_document(png_bytes, "scan.png")

        assert isinstance(result, ExtractionResult)
        mock_ocr.assert_called_once()

    def test_image_result_has_ocr_method(self):
        """Image extraction result has extraction_method='ocr'."""
        mock_result = _make_extraction_result(method="ocr")
        png_bytes = _make_fake_png_bytes()

        with patch("app.parsing.orchestrator.extract_ocr", return_value=mock_result):
            result = extract_document(png_bytes, "image.png")

        assert result.extraction_method == "ocr"

    def test_corrupted_image_raises_runtime_error(self):
        """Corrupted image bytes raise RuntimeError."""
        with pytest.raises(RuntimeError, match="Could not open image"):
            extract_document(b"not-an-image-at-all", "image.jpg")


# ---------------------------------------------------------------------------
# Scanned PDF routing (mocked OCR)
# ---------------------------------------------------------------------------


class TestScannedPdfRouting:

    def test_scanned_pdf_routes_to_ocr(self):
        """
        A blank (scanned) PDF is detected as SCANNED_PDF and routes to OCR.
        We mock extract_ocr to return a successful result for each page.
        """
        pdf_bytes = _make_blank_pdf(pages=2)
        mock_result = _make_extraction_result()

        with patch("app.parsing.orchestrator.extract_ocr", return_value=mock_result):
            result = extract_document(pdf_bytes, "scanned.pdf")

        assert isinstance(result, ExtractionResult)
        assert result.extraction_method == "ocr"

    def test_scanned_pdf_pages_count_is_correct(self):
        """pages_count reflects the actual number of PDF pages."""
        pdf_bytes = _make_blank_pdf(pages=3)
        mock_result = _make_extraction_result()

        with patch("app.parsing.orchestrator.extract_ocr", return_value=mock_result):
            result = extract_document(pdf_bytes, "scanned.pdf")

        assert result.pages_count == 3

    def test_scanned_pdf_block_labels_have_page_prefix(self):
        """
        Block labels from scanned PDFs are prefixed with 'pg{page}_'.
        Example: "b0" from page 1 becomes "pg1_b0".
        """
        pdf_bytes = _make_blank_pdf(pages=2)
        # Return different labels per page to check prefixing
        mock_result = _make_extraction_result(
            items=[_make_content_item(label="b0")]
        )

        with patch("app.parsing.orchestrator.extract_ocr", return_value=mock_result):
            result = extract_document(pdf_bytes, "scanned.pdf")

        labels = [item.label for item in result.content]
        # All labels should start with pg{N}_
        for label in labels:
            assert label.startswith("pg")
            assert "_b" in label

    def test_all_blank_pages_raises_text_not_found(self):
        """
        If ALL pages produce no OCR results (blank/unreadable),
        extract_document raises ValueError with TEXT_NOT_FOUND.
        """
        pdf_bytes = _make_blank_pdf(pages=2)

        # OCR raises ValueError for each blank page → orchestrator collects 0 items
        with patch(
            "app.parsing.orchestrator.extract_ocr",
            side_effect=ValueError("[TEXT_NOT_FOUND] no text"),
        ):
            with pytest.raises(ValueError, match="TEXT_NOT_FOUND"):
                extract_document(pdf_bytes, "blank_scan.pdf")

    def test_partial_blank_pages_are_skipped(self):
        """
        Pages that produce no OCR results are silently skipped.
        Pages with results are included in the final output.
        """
        pdf_bytes = _make_blank_pdf(pages=3)
        good_result = _make_extraction_result(
            items=[_make_content_item(label="b0", confidence=0.9)]
        )
        no_text_error = ValueError("[TEXT_NOT_FOUND] blank page")

        # Page 0: success, Page 1: no text (skip), Page 2: success
        with patch(
            "app.parsing.orchestrator.extract_ocr",
            side_effect=[good_result, no_text_error, good_result],
        ):
            result = extract_document(pdf_bytes, "mixed_scan.pdf")

        # Should have blocks from pages 0 and 2, not page 1
        assert len(result.content) == 2
        assert result.pages_count == 3  # total pages still reflects PDF structure


# ---------------------------------------------------------------------------
# Output homogeneity
# ---------------------------------------------------------------------------


class TestOutputHomogeneity:

    def test_native_and_ocr_return_same_schema(self):
        """
        Both native and OCR paths return ExtractionResult with the same
        required fields (pages_count, extraction_method, content).
        """
        # Native path
        native_pdf = _make_native_pdf("Test content " * 10)
        native_result = extract_document(native_pdf, "native.pdf")

        # OCR path (mocked)
        mock_ocr_result = _make_extraction_result()
        png_bytes = _make_fake_png_bytes()
        with patch("app.parsing.orchestrator.extract_ocr", return_value=mock_ocr_result):
            ocr_result = extract_document(png_bytes, "scan.png")

        # Both must have the same fields
        for result in [native_result, ocr_result]:
            assert hasattr(result, "pages_count")
            assert hasattr(result, "extraction_method")
            assert hasattr(result, "content")
            assert isinstance(result.content, list)
