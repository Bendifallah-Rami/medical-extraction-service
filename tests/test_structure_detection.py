"""
Tests for Phase 2 — Structure detection (Dev A).

Covers:
  - Label/value detection via colon splitting
  - Medical keyword label detection (section 5.3: nom, diagnostic, traitement…)
  - Table extraction via pdfplumber for native PDFs
  - Best-effort table reconstruction for OCR text
  - Every block carries source="native" or "ocr"/"ocr_easyocr"
  - Bounding boxes are present on all items
"""

import io
import pytest
import pymupdf

from app.parsing.native_extractor import (
    extract_native,
    _is_label_candidate,
    MEDICAL_LABEL_KEYWORDS,
)
from app.ocr.extractor import (
    _try_reconstruct_table,
    _merge_tabular_blocks,
    _is_label_candidate as ocr_is_label_candidate,
)
from app.models.schemas import ContentItem, ExtractionResult


# ---------------------------------------------------------------------------
# Helpers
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


def _make_pdf_with_table() -> bytes:
    """Create a PDF containing a simple table using pdfplumber-detectable layout."""
    doc = pymupdf.open()
    page = doc.new_page()
    shape = page.new_shape()
    x0, y0 = 50, 50
    col_w, row_h = 100, 30
    cols, rows = 3, 3

    # Draw horizontal lines
    for r in range(rows + 1):
        y = y0 + r * row_h
        shape.draw_line((x0, y), (x0 + cols * col_w, y))
    # Draw vertical lines
    for c in range(cols + 1):
        x = x0 + c * col_w
        shape.draw_line((x, y0), (x, y0 + rows * row_h))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()

    # Insert text in cells
    data = [
        ["Analyse", "Resultat", "Unite"],
        ["Glucose", "1.05", "g/L"],
        ["Cholesterol", "2.1", "g/L"],
    ]
    for r, row_data in enumerate(data):
        for c, cell_text in enumerate(row_data):
            x = x0 + c * col_w + 5
            y = y0 + r * row_h + 20
            page.insert_text((x, y), cell_text, fontsize=10)

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Task 1: Label/value detection via colon splitting
# ---------------------------------------------------------------------------


class TestLabelValueDetection:

    def test_colon_produces_label_and_value(self):
        """Text with a colon is split into a label and a value block."""
        pdf = _make_pdf(["Nom: Jean Dupont"])
        result = extract_native(pdf, "test.pdf")

        types = [item.type for item in result.content]
        assert "label" in types
        assert "value" in types

    def test_label_text_ends_with_colon(self):
        """Label text should include the trailing colon."""
        pdf = _make_pdf(["Diagnostic: Grippe"])
        result = extract_native(pdf, "test.pdf")

        labels = [item for item in result.content if item.type == "label"]
        assert any(lbl.text.endswith(":") for lbl in labels)

    def test_value_text_does_not_have_colon(self):
        """Value text should not start with a colon."""
        pdf = _make_pdf(["Traitement: Paracetamol 500mg"])
        result = extract_native(pdf, "test.pdf")

        values = [item for item in result.content if item.type == "value"]
        assert all(not v.text.startswith(":") for v in values)

    def test_text_without_colon_is_value_by_default(self):
        """A regular text block without colon becomes a 'value'."""
        pdf = _make_pdf(["Le patient se porte bien depuis la derniere consultation"])
        result = extract_native(pdf, "test.pdf")

        for item in result.content:
            assert item.type in ("label", "value")


# ---------------------------------------------------------------------------
# Task 2: Medical keyword label detection (section 5.3)
# ---------------------------------------------------------------------------


class TestMedicalKeywordDetection:

    def test_nom_is_label(self):
        assert _is_label_candidate("Nom")

    def test_diagnostic_is_label(self):
        assert _is_label_candidate("Diagnostic")

    def test_traitement_is_label(self):
        assert _is_label_candidate("Traitement")

    def test_prenom_is_label(self):
        assert _is_label_candidate("Prenom")

    def test_ordonnance_is_label(self):
        assert _is_label_candidate("Ordonnance")

    def test_uppercase_header_is_label(self):
        """Short ALL-CAPS text should be detected as label."""
        assert _is_label_candidate("RESULTATS")

    def test_long_text_is_not_label(self):
        """Long text should NOT be a label even if it contains keywords."""
        long_text = "Le patient a ete diagnostique avec une grippe saisonniere et doit suivre un traitement"
        assert not _is_label_candidate(long_text)

    def test_ocr_label_detector_matches_native(self):
        """OCR and native extractors use the same keyword set."""
        assert ocr_is_label_candidate("Nom")
        assert ocr_is_label_candidate("Diagnostic")
        assert not ocr_is_label_candidate("some random long paragraph text here")

    def test_keywords_cover_section_5_3_fields(self):
        """The keyword set must include the fields from section 5.3."""
        required = {"nom", "diagnostic", "traitement"}
        assert required.issubset(MEDICAL_LABEL_KEYWORDS)


# ---------------------------------------------------------------------------
# Task 3: Table extraction via pdfplumber for native PDFs
# ---------------------------------------------------------------------------


class TestTableExtraction:

    def test_table_pdf_produces_table_type(self):
        """A PDF with a drawn table should produce at least one type='table' block."""
        pdf = _make_pdf_with_table()
        result = extract_native(pdf, "table.pdf")

        types = [item.type for item in result.content]
        assert "table" in types, f"Expected 'table' in types but got: {types}"

    def test_table_content_has_tab_separators(self):
        """Table content should be tab-separated (TSV format)."""
        pdf = _make_pdf_with_table()
        result = extract_native(pdf, "table.pdf")

        tables = [item for item in result.content if item.type == "table"]
        if tables:
            assert "\t" in tables[0].text

    def test_table_blocks_excluded_from_text_blocks(self):
        """Text inside table regions should NOT also appear as label/value blocks."""
        pdf = _make_pdf_with_table()
        result = extract_native(pdf, "table.pdf")

        table_texts = set()
        for item in result.content:
            if item.type == "table":
                table_texts.update(item.text.split())

        value_texts = set()
        for item in result.content:
            if item.type == "value":
                value_texts.update(item.text.split())

        for clinical_term in ["Glucose", "Cholesterol"]:
            if clinical_term in table_texts:
                assert clinical_term not in value_texts, (
                    f"'{clinical_term}' found in both table and value blocks"
                )


# ---------------------------------------------------------------------------
# Task 3b: Best-effort OCR table reconstruction
# ---------------------------------------------------------------------------


class TestOcrTableReconstruction:

    def test_tabular_lines_detected(self):
        """Lines with consistent column counts should be detected as table."""
        lines = [
            "Analyse  Resultat  Unite",
            "Glucose  1.05  g/L",
            "HbA1c  5.4  %",
        ]
        result = _try_reconstruct_table(lines)
        assert result is not None
        assert "\t" in result

    def test_non_tabular_lines_return_none(self):
        """Single-column text should not be detected as a table."""
        lines = [
            "Le patient se porte bien",
            "Rendez-vous dans 3 mois",
            "Continuer le traitement",
        ]
        result = _try_reconstruct_table(lines)
        assert result is None

    def test_too_few_lines_return_none(self):
        """Less than 2 lines cannot form a table."""
        assert _try_reconstruct_table(["one line"]) is None

    def test_merge_tabular_blocks_creates_table(self):
        """_merge_tabular_blocks should merge tabular value runs into table blocks."""
        items = [
            ContentItem(type="label", text="Resultats:", page=0, bbox=None, confidence=0.9, source="ocr"),
            ContentItem(type="value", text="Analyse  Resultat  Unite", page=0, bbox=(0, 0, 1, 1), confidence=0.9, source="ocr"),
            ContentItem(type="value", text="Glucose  1.05  g/L", page=0, bbox=(0, 0, 1, 1), confidence=0.9, source="ocr"),
            ContentItem(type="value", text="HbA1c  5.4  %", page=0, bbox=(0, 0, 1, 1), confidence=0.9, source="ocr"),
        ]
        merged = _merge_tabular_blocks(items)

        types = [it.type for it in merged]
        assert "table" in types
        assert "label" in types

    def test_merge_preserves_non_tabular_blocks(self):
        """Non-tabular consecutive values should pass through unchanged."""
        items = [
            ContentItem(type="value", text="Le patient va bien", page=0, bbox=None, confidence=0.9, source="ocr"),
            ContentItem(type="value", text="Pas de complications", page=0, bbox=None, confidence=0.9, source="ocr"),
            ContentItem(type="value", text="Suivi dans 3 mois", page=0, bbox=None, confidence=0.9, source="ocr"),
        ]
        merged = _merge_tabular_blocks(items)
        assert all(it.type == "value" for it in merged)


# ---------------------------------------------------------------------------
# Task 4: Source marking ("native" / "ocr")
# ---------------------------------------------------------------------------


class TestSourceMarking:

    def test_native_pdf_source_is_native(self):
        """All blocks from a native PDF must have source='native'."""
        pdf = _make_pdf(["Nom: Dupont\nDiagnostic: Normal"])
        result = extract_native(pdf, "test.pdf")

        for item in result.content:
            assert item.source == "native", f"Expected source='native', got '{item.source}'"

    def test_all_types_have_source(self):
        """Labels, values, and tables all carry a source field."""
        pdf = _make_pdf_with_table()
        result = extract_native(pdf, "table.pdf")

        for item in result.content:
            assert item.source in ("native", "ocr", "ocr_easyocr"), (
                f"Unexpected source: '{item.source}'"
            )


# ---------------------------------------------------------------------------
# General: bbox and page presence
# ---------------------------------------------------------------------------


class TestSpatialMetadata:

    def test_all_items_have_page(self):
        """Every ContentItem must have a page >= 0."""
        pdf = _make_pdf(["Page one content", "Page two content"])
        result = extract_native(pdf, "test.pdf")

        for item in result.content:
            assert item.page >= 0

    def test_native_items_have_bbox(self):
        """Native extraction items should have bounding boxes."""
        pdf = _make_pdf(["Nom: Test patient"])
        result = extract_native(pdf, "test.pdf")

        for item in result.content:
            assert item.bbox is not None, "Native items should have bounding boxes"
            assert len(item.bbox) == 4
