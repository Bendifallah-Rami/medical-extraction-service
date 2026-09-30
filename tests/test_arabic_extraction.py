"""
test_arabic_extraction.py
=========================

Tests for all Arabic-alignment functions, plus an integration test that
runs the full native-extraction pipeline on three real PDFs and writes
the results to plain-text files for human review.

Functions covered
-----------------
bidi_utils.py
  _is_rtl(char)                    -- char-level RTL bidi-class check
  _arabic_words(text)              -- group consecutive RTL chars into tokens
  _presentation_forms_are_visual() -- detect Presentation Form visual glyphs
  arabic_words_look_reversed()     -- char-level reversal heuristic
  reconstruct_line_text()          -- char-level fix-up entry point
  spans_have_ltr_visual_order()    -- NEW: detect Chrome/Skia LTR word order
  fix_arabic_word_order()          -- NEW: reverse word-token sequence

native_extractor.py
  _has_rtl(text)                   -- cheap RTL guard
  _fix_rtl_text(text)              -- adapter -> reconstruct_line_text
  _join_block_text(block)          -- span/line assembler (now 2-step fix)
"""

from __future__ import annotations

import pathlib

import pytest

from app.parsing.native_extractor import (
    extract_native,
    _has_rtl,
    _fix_rtl_text,
    _join_block_text,
)
from app.parsing.bidi_utils import (
    arabic_words_look_reversed,
    reconstruct_line_text,
    spans_have_ltr_visual_order,
    fix_arabic_word_order,
)
from app.models.schemas import ExtractionResult

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_REPO_ROOT = pathlib.Path(__file__).parent.parent

_PDFS = {
    "document_sans_titre": (
        _REPO_ROOT / "Document sans titre.pdf",
        _REPO_ROOT / "arabic_extraction_result.txt",
    ),
    "arabic_mixed_test": (
        _REPO_ROOT / "arabic_mixed_test.pdf",
        _REPO_ROOT / "arabic_mixed_extraction_result.txt",
    ),
    "bac_2026": (
        _REPO_ROOT / "BAC 2026.pdf",
        _REPO_ROOT / "bac2026_extraction_result.txt",
    ),
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_pdf(path: pathlib.Path) -> bytes:
    if not path.exists():
        pytest.skip(f"PDF not found: {path}")
    return path.read_bytes()


def _render_result_as_text(result: ExtractionResult, pdf_name: str) -> str:
    lines: list[str] = []
    lines.append("=" * 70)
    lines.append(f"ARABIC EXTRACTION RESULT -- {pdf_name}")
    lines.append("=" * 70)
    lines.append(f"Extraction method : {result.extraction_method}")
    lines.append(f"Pages             : {result.pages_count}")
    lines.append(f"Total blocks      : {len(result.content)}")
    lines.append("")

    for idx, item in enumerate(result.content, start=1):
        lines.append(f"-- Block {idx:03d} " + "-" * 50)
        lines.append(f"  type       : {item.type}")
        lines.append(f"  page       : {item.page}")
        lines.append(f"  confidence : {item.confidence:.2f}")
        lines.append(f"  source     : {item.source}")
        if item.bbox:
            x0, y0, x1, y1 = item.bbox
            lines.append(f"  bbox       : ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f})")
        lines.append("  text       :")
        for tl in item.text.splitlines():
            lines.append(f"    {tl}")
        lines.append("")

    lines.append("=" * 70)
    lines.append("END OF REPORT")
    lines.append("=" * 70)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Unit tests -- _has_rtl
# ---------------------------------------------------------------------------


class TestHasRtl:
    def test_pure_arabic_is_rtl(self):
        assert _has_rtl("مرحبا") is True

    def test_latin_only_is_not_rtl(self):
        assert _has_rtl("Hello World 123") is False

    def test_mixed_string_is_rtl(self):
        assert _has_rtl("Patient: أحمد") is True

    def test_empty_string_is_not_rtl(self):
        assert _has_rtl("") is False

    def test_digits_only_are_not_rtl(self):
        assert _has_rtl("12345") is False

    def test_arabic_indic_digits_are_rtl(self):
        assert _has_rtl("٢٠٢٥") is True


# ---------------------------------------------------------------------------
# Unit tests -- arabic_words_look_reversed
# ---------------------------------------------------------------------------


class TestArabicWordsLookReversed:
    def test_logical_arabic_not_reversed(self):
        assert arabic_words_look_reversed("الطبيب") is False

    def test_empty_string_not_reversed(self):
        assert arabic_words_look_reversed("") is False

    def test_latin_only_not_reversed(self):
        assert arabic_words_look_reversed("Patient Name") is False

    def test_returns_bool(self):
        assert isinstance(arabic_words_look_reversed("بيبطلا"), bool)


# ---------------------------------------------------------------------------
# Unit tests -- reconstruct_line_text
# ---------------------------------------------------------------------------


class TestReconstructLineText:
    def test_latin_text_unchanged(self):
        text = "Patient: Jean Dupont"
        assert reconstruct_line_text(text) == text

    def test_returns_string(self):
        result = reconstruct_line_text("\u0671\u0644\u0637\u0628\u064a\u0628")
        assert isinstance(result, str) and len(result) > 0

    def test_whitespace_stripped(self):
        text = "   مرحبا   "
        result = reconstruct_line_text(text)
        assert result == result.strip()


# ---------------------------------------------------------------------------
# Unit tests -- spans_have_ltr_visual_order  (NEW)
# ---------------------------------------------------------------------------


class TestSpansHaveLtrVisualOrder:
    """Tests for the Chrome/Skia span-origin detection."""

    def test_increasing_origins_is_ltr_visual(self):
        """Monotonically increasing x-origins = Chrome visual LTR storage."""
        assert spans_have_ltr_visual_order([100.0, 150.0, 200.0, 250.0]) is True

    def test_decreasing_origins_is_not_ltr_visual(self):
        """Decreasing x-origins = RTL or single-span logical storage."""
        assert spans_have_ltr_visual_order([500.0, 400.0, 300.0]) is False

    def test_single_origin_returns_false(self):
        """Single span gives no directional information."""
        assert spans_have_ltr_visual_order([300.0]) is False

    def test_empty_list_returns_false(self):
        assert spans_have_ltr_visual_order([]) is False

    def test_all_same_returns_false(self):
        """Identical origins (e.g. same-position stacked spans) -> no trend."""
        assert spans_have_ltr_visual_order([200.0, 200.0, 200.0]) is False

    def test_net_increase_with_dip_still_ltr(self):
        """Last > first is the criterion, small dips in the middle are OK."""
        assert spans_have_ltr_visual_order([100.0, 90.0, 300.0]) is True


# ---------------------------------------------------------------------------
# Unit tests -- fix_arabic_word_order  (NEW)
# ---------------------------------------------------------------------------


class TestFixArabicWordOrder:
    """Tests for the word-level RTL fix for Chrome/Skia PDFs."""

    def test_reverses_arabic_line_when_ltr_visual(self):
        """Words must be reversed when origin_xs increase (Chrome pattern)."""
        # Simulated Chrome output: visually leftmost word first
        text = "الشعبية الديمقراطية الجزائرية الجمهورية"
        origins = [100.0, 150.0, 220.0, 310.0]   # increasing = LTR visual
        result = fix_arabic_word_order(text, origin_xs=origins)
        assert result == "الجمهورية الجزائرية الديمقراطية الشعبية"

    def test_no_change_for_single_span(self):
        """Single origin -> not enough signal -> leave text alone."""
        text = "الجمهورية الجزائرية الديمقراطية الشعبية"
        result = fix_arabic_word_order(text, origin_xs=[550.0])
        assert result == text

    def test_no_change_for_decreasing_origins(self):
        """Decreasing origins = already in logical RTL storage -> no change."""
        text = "الجمهورية الجزائرية الديمقراطية الشعبية"
        result = fix_arabic_word_order(text, origin_xs=[550.0, 400.0, 250.0])
        assert result == text

    def test_latin_line_not_reversed(self):
        """Latin-dominant lines must never be touched."""
        text = "République Algérienne Démocratique et Populaire"
        origins = [50.0, 100.0, 200.0, 300.0]
        result = fix_arabic_word_order(text, origin_xs=origins)
        assert result == text

    def test_empty_origins_returns_unchanged(self):
        result = fix_arabic_word_order("مرحبا بالعالم", origin_xs=[])
        assert result == "مرحبا بالعالم"


# ---------------------------------------------------------------------------
# Unit tests -- _fix_rtl_text
# ---------------------------------------------------------------------------


class TestFixRtlText:
    def test_delegates_to_reconstruct(self):
        samples = ["مريض", "Patient: أحمد", "Hello World", ""]
        for sample in samples:
            assert _fix_rtl_text(sample) == reconstruct_line_text(sample)

    def test_does_not_crash_on_multiline(self):
        result = _fix_rtl_text("الطبيب\nالمريض")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Unit tests -- _join_block_text
# ---------------------------------------------------------------------------


class TestJoinBlockText:
    def _make_block(self, lines: list[list[tuple[str, float]]]) -> dict:
        """Build a minimal PyMuPDF block dict with text + origin_x per span."""
        return {
            "lines": [
                {
                    "spans": [
                        {"text": text, "origin": (ox, 100.0)}
                        for text, ox in spans
                    ]
                }
                for spans in lines
            ]
        }

    def test_single_span(self):
        block = self._make_block([[("مرحبا", 550.0)]])
        result = _join_block_text(block)
        assert isinstance(result, str) and len(result) > 0

    def test_multiple_lines_have_newline(self):
        block = self._make_block([[("Line one", 50.0)], [("Line two", 50.0)]])
        result = _join_block_text(block)
        assert "\n" in result

    def test_empty_block(self):
        block = {"lines": []}
        assert _join_block_text(block) == ""

    def test_arabic_block_no_crash(self):
        block = self._make_block([[("الطبيب المعالج", 550.0)]])
        result = _join_block_text(block)
        assert isinstance(result, str) and len(result.strip()) > 0

    def test_chrome_style_word_order_fixed(self):
        """Multi-span with increasing origins triggers word-order reversal."""
        # Simulate Chrome: 4 spans with increasing x = visual LTR
        block = self._make_block([[
            ("الشعبية ", 100.0),
            ("الديمقراطية ", 160.0),
            ("الجزائرية ", 240.0),
            ("الجمهورية", 330.0),
        ]])
        result = _join_block_text(block)
        # After word-order fix the first word in the string should be
        # the LAST visual word (logical first for RTL): الجمهورية
        assert result.strip().startswith("الجمهورية")


# ---------------------------------------------------------------------------
# Integration tests -- all three PDFs
# ---------------------------------------------------------------------------


class TestArabicPdfExtraction:
    """
    End-to-end test: runs extract_native() on each PDF, validates the result,
    and writes an updated .txt report.
    """

    @pytest.mark.parametrize("pdf_key", list(_PDFS.keys()))
    def test_extract_and_write_txt(self, pdf_key: str):
        pdf_path, output_path = _PDFS[pdf_key]
        pdf_bytes = _load_pdf(pdf_path)

        result = extract_native(
            pdf_bytes,
            pdf_path.name,
            request_id=f"test-{pdf_key}",
        )

        # -- Structural assertions ----------------------------------------
        assert isinstance(result, ExtractionResult)
        assert result.pages_count >= 1
        assert result.extraction_method == "native"
        assert len(result.content) > 0

        for item in result.content:
            assert item.source == "native"
            assert item.confidence == 1.0
            assert item.type in ("label", "value", "table")
            assert isinstance(item.text, str) and item.text.strip() != ""
            assert item.page >= 0

        # -- Arabic content present ---------------------------------------
        all_text = " ".join(item.text for item in result.content)
        has_arabic = any(
            "\u0600" <= ch <= "\u06FF"
            or "\u0750" <= ch <= "\u077F"
            or "\uFE70" <= ch <= "\uFEFF"
            for ch in all_text
        )
        assert has_arabic, (
            f"[{pdf_key}] No Arabic characters found in extracted text."
        )

        # -- BAC 2026 specific: header must be in correct logical order ----
        if pdf_key == "bac_2026":
            header_texts = [
                item.text for item in result.content
                if "الجمهورية" in item.text or "الشعبية" in item.text
            ]
            for ht in header_texts:
                # In logical order "الجمهورية" (Republic) comes BEFORE
                # "الشعبية" (Popular) in the string
                idx_j = ht.find("الجمهورية")
                idx_s = ht.find("الشعبية")
                if idx_j >= 0 and idx_s >= 0:
                    assert idx_j < idx_s, (
                        f"[bac_2026] Word order still reversed in: {ht!r}"
                    )

        # -- Write report --------------------------------------------------
        report = _render_result_as_text(result, pdf_path.name)
        output_path.write_text(report, encoding="utf-8")

        assert output_path.exists()
        assert output_path.stat().st_size > 0

        print(f"\n[{pdf_key}] {len(result.content)} blocks / "
              f"{result.pages_count} page(s) -> {output_path.name}")
