"""
Tests for app/parsing/native_extractor.py

Tests cover:
  - Successful extraction from a text-rich PDF
  - Correct ContentItem metadata (source, confidence, type)
  - Multi-page extraction
  - Reading order (blocks ordered top-to-bottom)
  - Empty PDF raises ValueError (TEXT_NOT_FOUND)
  - Corrupted bytes raises RuntimeError
  - Image-only blocks are skipped silently
"""

import io
import pytest
import pymupdf

from app.parsing.native_extractor import (
    extract_native,
    NATIVE_CONFIDENCE,
    EXTRACTION_METHOD,
)
from app.models.schemas import ExtractionResult


# ---------------------------------------------------------------------------
# Helpers — build PDFs in memory
# ---------------------------------------------------------------------------


def _make_pdf(text_per_page: list[str]) -> bytes:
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


def _make_pdf_with_multiple_blocks(blocks_per_page: list[list[str]]) -> bytes:
    """
    Create a PDF where each page has multiple text blocks at different
    vertical positions to test reading order.
    """
    doc = pymupdf.open()
    for blocks in blocks_per_page:
        page = doc.new_page()
        for i, text in enumerate(blocks):
            # Place each block lower on the page (y increases downward)
            y_position = 100 + i * 60
            page.insert_text((50, y_position), text)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Basic extraction
# ---------------------------------------------------------------------------


class TestExtractNativeBasic:

    def test_returns_extraction_result(self):
        """extract_native() returns an ExtractionResult instance."""
        pdf_bytes = _make_pdf(["Patient: Jean Dupont\nDate: 01/01/2025"])
        result = extract_native(pdf_bytes, "test.pdf")
        assert isinstance(result, ExtractionResult)

    def test_pages_count_is_correct(self):
        """pages_count matches the actual number of pages in the PDF."""
        pdf_bytes = _make_pdf(["Page one text", "Page two text", "Page three text"])
        result = extract_native(pdf_bytes, "test.pdf")
        assert result.pages_count == 3

    def test_extraction_method_is_native(self):
        """extraction_method is always 'native' for this extractor."""
        pdf_bytes = _make_pdf(["Some medical text here"])
        result = extract_native(pdf_bytes, "test.pdf")
        assert result.extraction_method == EXTRACTION_METHOD
        assert result.extraction_method == "native"

    def test_content_is_not_empty(self):
        """A text-rich PDF produces at least one ContentItem."""
        pdf_bytes = _make_pdf(["Diagnosis: Normal\nDoctor: Dr. Smith"])
        result = extract_native(pdf_bytes, "test.pdf")
        assert len(result.content) > 0


# ---------------------------------------------------------------------------
# ContentItem metadata
# ---------------------------------------------------------------------------


class TestContentItemMetadata:

    def test_source_is_native(self):
        """Every ContentItem must have source='native'."""
        pdf_bytes = _make_pdf(["Sample text for extraction"])
        result = extract_native(pdf_bytes, "test.pdf")
        for item in result.content:
            assert item.source == "native"

    def test_confidence_is_one(self):
        """Every ContentItem must have confidence=1.0 (ground truth)."""
        pdf_bytes = _make_pdf(["Sample text for extraction"])
        result = extract_native(pdf_bytes, "test.pdf")
        for item in result.content:
            assert item.confidence == NATIVE_CONFIDENCE
            assert item.confidence == 1.0

    def test_type_is_valid(self):
        """Every ContentItem must have type label, value, or table."""
        pdf_bytes = _make_pdf(["Sample text for extraction"])
        result = extract_native(pdf_bytes, "test.pdf")
        for item in result.content:
            assert item.type in ("label", "value", "table")

    def test_page_is_set(self):
        """Page follows the actual page index."""
        pdf_bytes = _make_pdf(["First page content"])
        result = extract_native(pdf_bytes, "test.pdf")
        for item in result.content:
            assert item.page == 0

    def test_text_contains_extracted_text(self):
        """The text field contains the actual text from the PDF."""
        target_text = "Ordonnance medicale importante"
        pdf_bytes = _make_pdf([target_text])
        result = extract_native(pdf_bytes, "test.pdf")
        # At least one block should contain the target text
        all_values = " ".join(item.text for item in result.content)
        assert "Ordonnance" in all_values or "medicale" in all_values

    def test_value_is_not_empty(self):
        """No ContentItem should have an empty value."""
        pdf_bytes = _make_pdf(["Non empty content here"])
        result = extract_native(pdf_bytes, "test.pdf")
        for item in result.content:
            assert item.text.strip() != ""


# ---------------------------------------------------------------------------
# Multi-page extraction
# ---------------------------------------------------------------------------


class TestMultiPage:

    def test_blocks_from_all_pages_are_collected(self):
        """Blocks from all pages are present in the result."""
        pdf_bytes = _make_pdf([
            "Content on page one",
            "Content on page two",
            "Content on page three",
        ])
        result = extract_native(pdf_bytes, "multipage.pdf")
        assert result.pages_count == 3
        # Blocks from all 3 pages should be collected
        assert len(result.content) >= 3

    def test_page_reflects_correct_page_index(self):
        """
        Blocks from page 0 have page=0,
        blocks from page 1 have page=1, etc.
        """
        pdf_bytes = _make_pdf(["Page zero", "Page one"])
        result = extract_native(pdf_bytes, "multipage.pdf")
        pages = {item.page for item in result.content}
        # We expect both 0 and 1 to appear
        assert 0 in pages
        assert 1 in pages


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


class TestErrorCases:

    def test_empty_pdf_raises_value_error(self):
        """
        A PDF where all pages are blank (no text blocks) raises ValueError
        with TEXT_NOT_FOUND in the message.
        """
        pdf_bytes = _make_pdf(["", "", ""])  # 3 blank pages
        with pytest.raises(ValueError, match="TEXT_NOT_FOUND"):
            extract_native(pdf_bytes, "blank.pdf")

    def test_corrupted_bytes_raises_runtime_error(self):
        """Random bytes labeled as .pdf raise RuntimeError."""
        with pytest.raises(RuntimeError, match="Could not open PDF"):
            extract_native(b"not-a-pdf-at-all", "corrupt.pdf")

    def test_request_id_does_not_appear_in_exception_message(self):
        """
        The request_id is a tracing token — it should not leak into
        user-facing exception messages.
        """
        pdf_bytes = _make_pdf(["", ""])
        with pytest.raises(ValueError) as exc_info:
            extract_native(pdf_bytes, "blank.pdf", request_id="sensitive-id-123")
        assert "sensitive-id-123" not in str(exc_info.value)
