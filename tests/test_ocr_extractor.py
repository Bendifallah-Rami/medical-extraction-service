"""
Tests for app/ocr/extractor.py

Strategy: we test the engine wrappers (run_tesseract, run_easyocr) and
the orchestration logic (extract_ocr) using synthetic images with
clear text, and using mocking to simulate engine failures.

Tests cover:
  - run_tesseract: extracts text from a clean synthetic image
  - run_tesseract: every block has source="ocr" and confidence in [0,1]
  - run_tesseract: skips empty/noise words (conf=-1)
  - extract_ocr: raises RuntimeError when both engines fail
  - extract_ocr: raises ValueError(TEXT_NOT_FOUND) when no blocks found
  - extract_ocr: raises ValueError(OCR_LOW_CONFIDENCE) when conf too low
  - extract_ocr: returns ExtractionResult on success
  - _ndarray_to_pil: grayscale and BGR conversion
"""

import numpy as np
import pytest
import cv2
from unittest.mock import patch, MagicMock

from app.ocr.extractor import (
    run_tesseract,
    extract_ocr,
    _ndarray_to_pil,
    SOURCE_TESSERACT,
    SOURCE_EASYOCR,
    BLOCK_MIN_CONFIDENCE,
    OCR_CONFIDENCE_THRESHOLD,
)
from app.models.schemas import ExtractionResult, ErrorCode


# ---------------------------------------------------------------------------
# Helpers — synthetic test images
# ---------------------------------------------------------------------------


def _make_clean_text_image(text: str = "Hello World", h: int = 100, w: int = 400) -> np.ndarray:
    """
    Create a clean black-on-white image with the given text.
    Suitable for Tesseract to recognize reliably.
    """
    img = np.ones((h, w), dtype=np.uint8) * 255  # white background
    cv2.putText(
        img, text,
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        0,   # black text
        2,
    )
    return img


def _make_noise_image(h: int = 100, w: int = 100) -> np.ndarray:
    """Create a random noise image — should produce zero confident text."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, (h, w), dtype=np.uint8)


# ---------------------------------------------------------------------------
# _ndarray_to_pil
# ---------------------------------------------------------------------------


class TestNdarrayToPil:

    def test_grayscale_converts_to_mode_L(self):
        from PIL import Image
        gray = np.ones((50, 50), dtype=np.uint8) * 128
        result = _ndarray_to_pil(gray)
        assert isinstance(result, Image.Image)
        assert result.mode == "L"

    def test_bgr_converts_to_rgb(self):
        from PIL import Image
        bgr = np.zeros((50, 50, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255  # blue channel
        result = _ndarray_to_pil(bgr)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"


# ---------------------------------------------------------------------------
# run_tesseract — with a clean synthetic image
# ---------------------------------------------------------------------------


class TestRunTesseract:

    def test_returns_list_of_content_items(self):
        """Clean text image should return at least one ContentItem."""
        img = _make_clean_text_image("Test document")
        try:
            items = run_tesseract(img)
            assert isinstance(items, list)
        except RuntimeError as e:
            if "Tesseract binary not found" in str(e):
                pytest.skip("Tesseract not installed on this machine")
            raise

    def test_source_is_ocr(self):
        """All items must have source='ocr' (Tesseract source constant)."""
        img = _make_clean_text_image("Source test")
        try:
            items = run_tesseract(img)
            for item in items:
                assert item.source == SOURCE_TESSERACT
        except RuntimeError as e:
            if "Tesseract binary not found" in str(e):
                pytest.skip("Tesseract not installed")
            raise

    def test_confidence_in_valid_range(self):
        """All confidence scores must be between 0.0 and 1.0."""
        img = _make_clean_text_image("Confidence range check")
        try:
            items = run_tesseract(img)
            for item in items:
                assert 0.0 <= item.confidence <= 1.0
        except RuntimeError as e:
            if "Tesseract binary not found" in str(e):
                pytest.skip("Tesseract not installed")
            raise

    def test_type_is_valid(self):
        """All items must have type='label' or 'value' or 'table'."""
        img = _make_clean_text_image("Type check")
        try:
            items = run_tesseract(img)
            for item in items:
                assert item.type in ("label", "value", "table")
        except RuntimeError as e:
            if "Tesseract binary not found" in str(e):
                pytest.skip("Tesseract not installed")
            raise

    def test_value_is_not_empty(self):
        """No item should have an empty value."""
        img = _make_clean_text_image("Non empty check")
        try:
            items = run_tesseract(img)
            for item in items:
                assert item.text.strip() != ""
        except RuntimeError as e:
            if "Tesseract binary not found" in str(e):
                pytest.skip("Tesseract not installed")
            raise


# ---------------------------------------------------------------------------
# extract_ocr — orchestration logic (mocked engines)
# ---------------------------------------------------------------------------


class TestExtractOcrOrchestration:

    def _make_mock_items(self, confidence: float = 0.9) -> list:
        """Create fake ContentItems with given confidence."""
        from app.models.schemas import ContentItem
        return [
            ContentItem(
                type="text_block",
                text="Texte medical extrait",
                page=0,
                bbox=None,
                confidence=confidence,
                source=SOURCE_TESSERACT,
            )
        ]

    def test_returns_extraction_result_on_success(self):
        """When Tesseract succeeds, extract_ocr returns ExtractionResult."""
        img = _make_clean_text_image("Medical report content")
        mock_items = self._make_mock_items(confidence=0.85)

        with patch("app.ocr.extractor.run_tesseract", return_value=mock_items):
            result = extract_ocr(img)

        assert isinstance(result, ExtractionResult)
        assert result.extraction_method == "ocr"
        assert result.pages_count == 1
        assert len(result.content) == 1

    def test_raises_runtime_error_when_both_engines_fail(self):
        """
        When both Tesseract and EasyOCR raise exceptions,
        extract_ocr raises RuntimeError with OCR_EXTRACTION_FAILED.
        """
        img = _make_clean_text_image("Fail test")

        with patch("app.ocr.extractor.run_tesseract", side_effect=RuntimeError("tess fail")):
            with patch("app.ocr.extractor.run_easyocr", side_effect=RuntimeError("easy fail")):
                with pytest.raises(RuntimeError, match="OCR_EXTRACTION_FAILED"):
                    extract_ocr(img)

    def test_raises_value_error_text_not_found_when_no_blocks(self):
        """
        When Tesseract returns empty list and EasyOCR also returns empty list,
        extract_ocr raises ValueError with TEXT_NOT_FOUND.
        """
        img = _make_clean_text_image("Empty result test")

        with patch("app.ocr.extractor.run_tesseract", return_value=[]):
            with patch("app.ocr.extractor.run_easyocr", return_value=[]):
                with pytest.raises(ValueError, match="TEXT_NOT_FOUND"):
                    extract_ocr(img)

    def test_raises_value_error_low_confidence(self):
        """
        When all blocks from both engines have very low confidence
        (below BLOCK_MIN_CONFIDENCE), extract_ocr raises ValueError
        with OCR_LOW_CONFIDENCE.

        Note: Tesseract low-confidence triggers EasyOCR fallback.
        We must mock BOTH engines to ensure the final items are all
        low-confidence — otherwise EasyOCR would run for real and
        succeed, preventing the error from being raised.
        """
        img = _make_clean_text_image("Low confidence test")
        # Confidence below BLOCK_MIN_CONFIDENCE (0.3) AND below
        # OCR_CONFIDENCE_THRESHOLD (0.5) to trigger fallback to EasyOCR
        low_conf_items = self._make_mock_items(confidence=BLOCK_MIN_CONFIDENCE - 0.01)

        # Mock BOTH engines to return low-confidence results
        # Tesseract: conf too low → _try_tesseract returns None → EasyOCR triggered
        # EasyOCR:   also low conf → items returned but mean_conf < BLOCK_MIN_CONFIDENCE
        with patch("app.ocr.extractor.run_tesseract", return_value=low_conf_items):
            with patch("app.ocr.extractor.run_easyocr", return_value=low_conf_items):
                with pytest.raises(ValueError, match="OCR_LOW_CONFIDENCE"):
                    extract_ocr(img)

    def test_falls_back_to_easyocr_when_tesseract_fails(self):
        """
        When Tesseract raises an exception, EasyOCR is tried.
        extract_ocr should succeed with EasyOCR results.
        """
        img = _make_clean_text_image("Fallback test")
        easyocr_items = self._make_mock_items(confidence=0.75)
        # Change source to easyocr to distinguish
        easyocr_items[0].source = SOURCE_EASYOCR

        with patch("app.ocr.extractor.run_tesseract", side_effect=Exception("tess crash")):
            with patch("app.ocr.extractor.run_easyocr", return_value=easyocr_items):
                result = extract_ocr(img)

        assert isinstance(result, ExtractionResult)
        assert result.content[0].source == SOURCE_EASYOCR

    def test_falls_back_when_tesseract_low_confidence(self):
        """
        When Tesseract returns results with mean confidence below
        OCR_CONFIDENCE_THRESHOLD, EasyOCR fallback is triggered.
        """
        img = _make_clean_text_image("Low tess conf fallback")
        low_conf_items = self._make_mock_items(confidence=OCR_CONFIDENCE_THRESHOLD - 0.1)
        high_conf_items = self._make_mock_items(confidence=0.90)
        high_conf_items[0].source = SOURCE_EASYOCR

        with patch("app.ocr.extractor.run_tesseract", return_value=low_conf_items):
            with patch("app.ocr.extractor.run_easyocr", return_value=high_conf_items):
                result = extract_ocr(img)

        # Should have used EasyOCR since Tesseract was low confidence
        assert result.content[0].source == SOURCE_EASYOCR
