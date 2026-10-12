"""
Tests for TrOCR handwritten text recognition — tests/test_trocr_extractor.py

Covers:
  - segment_lines: detects text lines, clusters into reading order, handles vertical lines
  - _split_tall_box: splits touching handwritten lines via projection profile
  - resolve_trocr_model: routes Latin vs Arabic checkpoints based on language
  - preprocess_htr: validates HTR-tailored preprocessing (no harsh Otsu binarization)
  - run_trocr (mocked): verifies processor/model inference and ContentItem generation
  - extract_trocr (mocked): verifies ExtractionResult schema and source attribution
  - extract_ocr(mode="handwritten") graceful fallback to EasyOCR
  - extract_document(mode="handwritten", lang="ar"): verifies end-to-end orchestrator routing
  - POST /extract/document(mode="handwritten", lang="ar"): verifies API endpoint
"""

import io
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from app.models.schemas import ContentItem, ExtractionResult
from app.ocr.extractor import extract_ocr, SOURCE_EASYOCR
from app.ocr.preprocessor import preprocess_htr
from app.ocr.trocr_extractor import (
    SOURCE_TROCR,
    TROCR_ARABIC_MODEL_NAME,
    TROCR_MODEL_NAME,
    _remove_vertical_lines,
    _sort_reading_order,
    _split_tall_box,
    extract_trocr,
    resolve_trocr_model,
    run_trocr,
    segment_lines,
)
from app.parsing.orchestrator import extract_document


# ---------------------------------------------------------------------------
# Test Helpers
# ---------------------------------------------------------------------------


def _make_sample_image(text_lines: list[str], h: int = 300, w: int = 500) -> np.ndarray:
    """Create a sample image with handwritten-like spaced lines."""
    img = np.ones((h, w, 3), dtype=np.uint8) * 255
    y = 50
    for line in text_lines:
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        y += 70
    return img


def _make_dummy_trocr_bundle(transcribed_texts: list[str]):
    """Create mock processor and model for deterministic, fast TrOCR testing."""
    mock_processor = MagicMock()
    mock_model = MagicMock()

    # Mock pixel_values tensor
    dummy_pixels = MagicMock()
    dummy_pixels.to.return_value = dummy_pixels
    mock_processor.return_value = MagicMock(pixel_values=dummy_pixels)

    # Mock model generate output
    batch_size = len(transcribed_texts)
    seqs = torch.zeros((batch_size, 5), dtype=torch.long)
    scores = (torch.zeros((batch_size, 10)),)
    mock_model.generate.return_value = MagicMock(sequences=seqs, scores=scores)

    # Mock transition scores
    mock_model.compute_transition_scores.return_value = torch.zeros((batch_size, 5))

    # Mock tokenizer decode
    mock_processor.batch_decode.return_value = transcribed_texts

    return mock_processor, mock_model, "cpu"


# ---------------------------------------------------------------------------
# Unit Tests — Line Segmentation & Preprocessing
# ---------------------------------------------------------------------------


class TestLineSegmentation:

    def test_segment_lines_detects_multiple_lines(self):
        """Should detect at least 3 distinct line bounding boxes."""
        img = _make_sample_image([
            "Patient: Marie Curie",
            "Ordonnance: Amoxicilline 500mg",
            "Posologie: 1 gélule 3 fois par jour",
        ])
        boxes = segment_lines(img)
        assert len(boxes) >= 3
        for x, y, w, h in boxes:
            assert w > 0 and h > 0
            assert 0 <= x < img.shape[1]
            assert 0 <= y < img.shape[0]

    def test_segment_lines_removes_vertical_column_lines(self):
        """A continuous vertical line must not merge distinct horizontal rows into one box."""
        img = np.ones((400, 500, 3), dtype=np.uint8) * 255
        # Line 1
        cv2.putText(img, "Prescription Row 1", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        # Line 2
        cv2.putText(img, "Prescription Row 2", (50, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        # Vertical column line passing through both rows
        cv2.line(img, (20, 20), (20, 350), (0, 0, 0), 3)

        boxes = segment_lines(img, max_box_height=70)
        # Both text rows must be segmented into distinct boxes, not 1 huge 350px box
        assert len(boxes) >= 2
        for _, _, _, h in boxes:
            assert h < 150

    def test_split_tall_box_splits_touching_lines(self):
        """_split_tall_box splits a tall multi-line contour at the projection valley."""
        # Create a synthetic binary patch with 2 text lines (top and bottom) separated by a 15px gap
        h, w = 80, 200
        patch = np.zeros((h, w), dtype=np.uint8)
        # Top line: rows 10 to 30
        patch[10:30, 20:180] = 255
        # Bottom line: rows 50 to 70
        patch[50:70, 20:180] = 255

        split_boxes = _split_tall_box(patch, x=10, y=10, w=w, h=h, max_h=50)
        assert len(split_boxes) >= 2
        for bx, by, bw, bh in split_boxes:
            assert bh < 70

    def test_segment_lines_empty_image_fallback(self):
        """Solid white image returns full image fallback box rather than crashing."""
        blank = np.ones((200, 300, 3), dtype=np.uint8) * 255
        boxes = segment_lines(blank)
        assert len(boxes) == 1
        assert boxes[0] == (0, 0, 300, 200)

    def test_sort_reading_order_arabic_rtl(self):
        """When is_rtl=True, boxes sharing the same horizontal line are sorted right-to-left."""
        # Two boxes on the same horizontal line (y=50)
        box_left = (50, 50, 80, 30)
        box_right = (300, 52, 80, 30)

        # LTR (Latin): left first
        ltr_sorted = _sort_reading_order([box_left, box_right], is_rtl=False)
        assert ltr_sorted[0] == box_left
        assert ltr_sorted[1] == box_right

        # RTL (Arabic): right first
        rtl_sorted = _sort_reading_order([box_left, box_right], is_rtl=True)
        assert rtl_sorted[0] == box_right
        assert rtl_sorted[1] == box_left

    def test_preprocess_htr_preserves_grayscale_dynamics(self):
        """HTR preprocessing does not binarize to pure {0, 255} binary pixels."""
        img = _make_sample_image(["Test HTR line"])
        preprocessed = preprocess_htr(img)
        unique_vals = np.unique(preprocessed)
        assert len(unique_vals) > 2


# ---------------------------------------------------------------------------
# Unit Tests — Model Resolution
# ---------------------------------------------------------------------------


class TestModelResolution:

    def test_resolve_trocr_model_arabic(self):
        assert resolve_trocr_model(lang="ar") == TROCR_ARABIC_MODEL_NAME
        assert resolve_trocr_model(lang="arabic") == TROCR_ARABIC_MODEL_NAME

    def test_resolve_trocr_model_latin(self):
        assert resolve_trocr_model(lang="fr") == TROCR_MODEL_NAME
        assert resolve_trocr_model(lang="en") == TROCR_MODEL_NAME
        assert resolve_trocr_model(lang="auto") == TROCR_MODEL_NAME

    def test_resolve_trocr_model_override(self):
        custom = "my-custom/checkpoint"
        assert resolve_trocr_model(lang="ar", model_name=custom) == custom


# ---------------------------------------------------------------------------
# Unit Tests — TrOCR Recognition (Mocked for Speed)
# ---------------------------------------------------------------------------


class TestTrOCRRecognition:

    def test_run_trocr_extracts_content_items(self):
        """run_trocr correctly processes crops and maps them to ContentItems."""
        img = _make_sample_image(["Patient: Jean Dupont", "Medicament: Doliprane"])
        bundle = _make_dummy_trocr_bundle(["Patient: Jean Dupont", "Medicament: Doliprane"])

        with patch("app.ocr.trocr_extractor.get_trocr_bundle", return_value=bundle):
            items = run_trocr(img, lang="fr")

        assert len(items) >= 2
        for item in items:
            assert item.source == SOURCE_TROCR
            assert 0.0 <= item.confidence <= 1.0

        types = [item.type for item in items]
        assert "label" in types
        assert "value" in types

    def test_extract_trocr_success_contract(self):
        """extract_trocr returns ExtractionResult with method 'ocr_trocr'."""
        img = _make_sample_image(["Ordonnance: Paracetamol"])
        bundle = _make_dummy_trocr_bundle(["Ordonnance: Paracetamol"])

        with patch("app.ocr.trocr_extractor.get_trocr_bundle", return_value=bundle):
            result = extract_trocr(img, filename="rx.png", lang="fr")

        assert isinstance(result, ExtractionResult)
        assert result.extraction_method == "ocr_trocr"
        assert result.pages_count == 1
        assert len(result.content) > 0


# ---------------------------------------------------------------------------
# Integration Tests — Orchestrator, Extractor & API Routing
# ---------------------------------------------------------------------------


class TestOrchestratorHandwrittenMode:

    def test_extract_document_routes_to_trocr_when_mode_handwritten(self):
        """When mode='handwritten', extract_document uses TrOCR and sets method to ocr_trocr."""
        img = _make_sample_image(["Docteur: House", "Poso: 2cp/jour"])
        _, encoded = cv2.imencode(".png", img)
        file_bytes = encoded.tobytes()

        mock_items = [
            ContentItem(
                type="label",
                text="Docteur",
                page=0,
                bbox=(10.0, 20.0, 100.0, 40.0),
                confidence=0.92,
                source=SOURCE_TROCR,
            ),
            ContentItem(
                type="value",
                text="House",
                page=0,
                bbox=(110.0, 20.0, 200.0, 40.0),
                confidence=0.92,
                source=SOURCE_TROCR,
            ),
        ]

        with patch("app.ocr.trocr_extractor.run_trocr", return_value=mock_items):
            result = extract_document(
                file_bytes,
                "prescription.png",
                mode="handwritten",
                lang="fr",
            )

        assert result.extraction_method == "ocr_trocr"
        assert len(result.content) == 2
        assert result.content[0].source == SOURCE_TROCR

    def test_extract_ocr_handwritten_falls_back_to_easyocr_on_trocr_failure(self):
        """When TrOCR raises an exception (e.g. offline/weights failure), extract_ocr falls back to EasyOCR."""
        img = _make_sample_image(["Amoxicilline 500mg"])
        easyocr_items = [
            ContentItem(
                type="value",
                text="Amoxicilline 500mg",
                page=0,
                bbox=(10.0, 10.0, 100.0, 30.0),
                confidence=0.85,
                source=SOURCE_EASYOCR,
            )
        ]

        # Simulate TrOCR crashing (e.g. HF download error), EasyOCR succeeding
        with patch("app.ocr.extractor._try_trocr", return_value=(None, "")):
            with patch("app.ocr.extractor.run_easyocr", return_value=easyocr_items):
                result = extract_ocr(img, mode="handwritten")

        assert isinstance(result, ExtractionResult)
        assert len(result.content) == 1
        assert result.content[0].source == SOURCE_EASYOCR

    def test_api_endpoint_accepts_mode_and_lang_parameters(self):
        """The FastAPI endpoint POST /extract/document accepts mode and lang parameters."""
        from fastapi.testclient import TestClient
        from main import app

        client = TestClient(app)

        img = _make_sample_image(["Rx: Ibuprofene 400mg"])
        _, encoded = cv2.imencode(".png", img)

        mock_items = [
            ContentItem(
                type="value",
                text="Ibuprofene 400mg",
                page=0,
                bbox=(10.0, 10.0, 150.0, 30.0),
                confidence=0.88,
                source=SOURCE_TROCR,
            )
        ]

        with patch("app.ocr.trocr_extractor.run_trocr", return_value=mock_items):
            response = client.post(
                "/extract/document",
                files={"file": ("ordonnance.png", encoded.tobytes(), "image/png")},
                data={"mode": "handwritten", "lang": "fr"},
            )

        assert response.status_code == 200
        payload = response.json()
        assert "_metadata" in payload
        assert payload["_metadata"]["extraction_method"] == "ocr_trocr"
        # Since Ibuprofene 400mg has dosage "400mg", it should map to prescription
        assert "prescription" in payload["content"]
        assert "Ibuprofene 400mg" in payload["content"]["prescription"]

    def test_auto_mode_detects_poor_ocr_and_routes_to_trocr(self):
        """When mode='auto' and printed OCR yields low plausibility/noise, pipeline routes to TrOCR."""
        from app.parsing.orchestrator import extract_document
        from app.ocr.extractor import SOURCE_TESSERACT

        img = _make_sample_image(["Amoxicilline 500mg", "1 gelule par jour"])
        _, encoded = cv2.imencode(".png", img)
        file_bytes = encoded.tobytes()

        # Simulate noisy printed OCR (such as Tesseract hallucinating symbols on handwriting)
        noisy_ocr_items = [
            ContentItem(
                type="value",
                text="١ | ( و | à م 1 à L ٠. 4 ١ eu ms ee ~ on LU | ES",
                page=0,
                bbox=(10.0, 10.0, 300.0, 50.0),
                confidence=0.52,
                source=SOURCE_TESSERACT,
            )
        ]
        # Simulate clean TrOCR HTR recognition
        trocr_items = [
            ContentItem(
                type="value",
                text="Amoxicilline 500mg 1 gelule 3 fois par jour",
                page=0,
                bbox=(10.0, 10.0, 300.0, 50.0),
                confidence=0.89,
                source=SOURCE_TROCR,
            )
        ]

        with patch("app.ocr.extractor.run_tesseract", return_value=noisy_ocr_items):
            with patch("app.ocr.trocr_extractor.run_trocr", return_value=trocr_items):
                result = extract_document(file_bytes, "ordonnance.png", mode="auto", lang="fr")

        assert result.extraction_method == "ocr_trocr"
        assert len(result.content) == 1
        assert "Amoxicilline" in result.content[0].text

    def test_resolve_tesseract_lang_avoids_arabic_on_french(self):
        """French hint should configure Tesseract with fra+eng without Arabic."""
        from app.ocr.extractor import resolve_tesseract_lang

        assert resolve_tesseract_lang("fr") == "fra+eng"
        assert resolve_tesseract_lang("fra") == "fra+eng"
        assert resolve_tesseract_lang("en") == "eng"
        assert resolve_tesseract_lang("ar") == "ara+eng"
        # auto defaults to fra+eng for Latin medical safety
        assert resolve_tesseract_lang("auto") == "fra+eng"

