"""
test_ms2_arabic_pipeline.py
===========================

Full end-to-end pipeline tests: PDF -> extract_native() -> map_to_ms2_format()
for all three Arabic test PDFs, as specified in EXTRACTION.md Section 8.

What this tests
---------------
1. label_mapper._normalize_label()
   - strips trailing colons
   - lowercases Latin text
   - strips Latin diacritics (NFD)
   - strips Arabic harakat (U+064B-U+065F)

2. label_mapper.map_label()
   - maps French labels (Diagnostic, Traitement, Allergies ...)
   - maps English labels (diagnosis, treatment, allergies ...)
   - maps Arabic labels (???????, ??????, ?????? ...)
   - returns None for NON_TRANSLATABLE_LABELS
   - returns None for unknown labels

3. ms2_mapper.map_to_ms2_format()
   - correct top-level envelope keys
   - only translatable fields in `content`
   - multi-line values concatenated with newline
   - ALL original blocks in _metadata (tables + excluded fields)

4. Integration on real PDFs -> JSON payload written to disk
"""

from __future__ import annotations

import json
import pathlib

import pytest

from app.parsing.label_mapper import (
    _normalize_label,
    map_label,
    NON_TRANSLATABLE_LABELS,
    LABEL_TO_MS2_KEY,
    DEFAULT_TRANSLATABLE_KEYS,
)
from app.parsing.ms2_mapper import map_to_ms2_format
from app.parsing.native_extractor import extract_native
from app.models.schemas import ContentItem, ExtractionResult

_REPO_ROOT = pathlib.Path(__file__).parent.parent

_PDFS = {
    "document_sans_titre": (
        _REPO_ROOT / "Document sans titre.pdf",
        _REPO_ROOT / "document_sans_titre_ms2_payload.json",
    ),
    "arabic_mixed_test": (
        _REPO_ROOT / "arabic_mixed_test.pdf",
        _REPO_ROOT / "arabic_mixed_ms2_payload.json",
    ),
    "bac_2026": (
        _REPO_ROOT / "BAC 2026.pdf",
        _REPO_ROOT / "bac2026_ms2_payload.json",
    ),
}


def _load_pdf(path: pathlib.Path) -> bytes:
    if not path.exists():
        pytest.skip(f"PDF not found: {path}")
    return path.read_bytes()


def _make_result(items: list[ContentItem]) -> ExtractionResult:
    return ExtractionResult(pages_count=1, extraction_method="native", content=items)


# ---------------------------------------------------------------------------
# Unit tests - _normalize_label
# ---------------------------------------------------------------------------

class TestNormalizeLabel:
    def test_strips_trailing_colon(self):
        assert _normalize_label("Diagnostic :") == "diagnostic"

    def test_lowercases(self):
        assert _normalize_label("TRAITEMENT") == "traitement"

    def test_strips_latin_accents(self):
        assert _normalize_label("Antecedents") == "antecedents"

    def test_strips_arabic_harakat(self):
        # U+064E = Arabic Fathah (diacritic) on top of ? in ???????
        with_diacritic = "\u0627\u0644\u062a\u064e\u0634\u062e\u064a\u0635"
        without_diacritic = "\u0627\u0644\u062a\u0634\u062e\u064a\u0635"
        assert _normalize_label(with_diacritic) == _normalize_label(without_diacritic)

    def test_empty_string(self):
        assert _normalize_label("") == ""

    def test_colon_only(self):
        assert _normalize_label(":") == ""


# ---------------------------------------------------------------------------
# Unit tests - map_label (French)
# ---------------------------------------------------------------------------

class TestMapLabelFrench:
    def test_diagnostic_maps_to_diagnosis(self):
        assert map_label("Diagnostic :") == "diagnosis"

    def test_traitement_maps_to_treatment(self):
        assert map_label("Traitement") == "treatment"

    def test_allergies_maps(self):
        assert map_label("Allergies :") == "allergies"

    def test_antecedents_maps_to_history(self):
        assert map_label("Antecedents") == "history"

    def test_ordonnance_maps_to_prescription(self):
        assert map_label("Ordonnance") == "prescription"

    def test_resultat_maps_to_findings(self):
        assert map_label("Resultat") == "findings"

    def test_observation_maps(self):
        assert map_label("Observation") == "observations"

    def test_non_translatable_nom_returns_none(self):
        assert map_label("Nom :") is None

    def test_non_translatable_date_returns_none(self):
        assert map_label("Date :") is None

    def test_unknown_label_returns_none(self):
        assert map_label("xyz inconnu") is None

    def test_empty_returns_none(self):
        assert map_label("") is None


# ---------------------------------------------------------------------------
# Unit tests - map_label (Arabic) ? real Unicode strings
# ---------------------------------------------------------------------------

class TestMapLabelArabic:
    def test_arabic_diagnosis_maps(self):
        assert map_label("التشخيص") == "diagnosis"        # ???????

    def test_arabic_treatment_maps(self):
        assert map_label("العلاج") == "treatment"              # ??????

    def test_arabic_prescription_maps(self):
        assert map_label("الوصفة") == "prescription"           # ??????

    def test_arabic_allergies_maps(self):
        assert map_label("حساسية") == "allergies"              # ??????

    def test_arabic_history_maps(self):
        assert map_label("السوابق") == "history"          # ???????

    def test_arabic_findings_maps(self):
        assert map_label("النتائج") == "findings"         # ???????

    def test_arabic_observations_maps(self):
        assert map_label("الملاحظات") == "observations"  # ?????????

    def test_arabic_non_translatable_patient_name(self):
        assert map_label("الاسم") is None                           # ?????

    def test_arabic_non_translatable_doctor(self):
        assert map_label("الطبيب") is None                     # ??????

    def test_arabic_non_translatable_date(self):
        assert map_label("تاريخ") is None                           # ?????

    def test_arabic_non_translatable_age(self):
        assert map_label("العمر") is None                           # ?????

    def test_arabic_unknown_returns_none(self):
        assert map_label("كلام مجهول") is None  # ???? ?????


# ---------------------------------------------------------------------------
# Unit tests - map_to_ms2_format
# ---------------------------------------------------------------------------

class TestMapToMs2Format:
    def test_envelope_keys_present(self):
        result = _make_result([
            ContentItem(type="label", text="Diagnostic :", page=0, confidence=1.0, source="native"),
            ContentItem(type="value", text="Hypertension", page=0, confidence=1.0, source="native"),
        ])
        payload = map_to_ms2_format(result, "REQ-001", "fr", "en")
        for key in ("request_id", "data_type", "source_language", "target_language", "content", "_metadata"):
            assert key in payload, f"Missing key: {key}"

    def test_translatable_french_label_in_content(self):
        result = _make_result([
            ContentItem(type="label", text="Diagnostic :", page=0, confidence=1.0, source="native"),
            ContentItem(type="value", text="Diabete", page=0, confidence=1.0, source="native"),
        ])
        payload = map_to_ms2_format(result, "R1", "fr", "en")
        assert payload["content"].get("diagnosis") == "Diabete"

    def test_arabic_diagnosis_label_in_content(self):
        result = _make_result([
            ContentItem(type="label", text="التشخيص", page=0, confidence=1.0, source="native"),
            ContentItem(type="value", text="ارتفاع ضغط الدم", page=0, confidence=1.0, source="native"),
        ])
        payload = map_to_ms2_format(result, "R2", "ar", "fr")
        assert "diagnosis" in payload["content"]

    def test_excluded_label_not_in_content(self):
        result = _make_result([
            ContentItem(type="label", text="Nom :", page=0, confidence=1.0, source="native"),
            ContentItem(type="value", text="Benali Mohamed", page=0, confidence=1.0, source="native"),
        ])
        payload = map_to_ms2_format(result, "R3", "fr", "en")
        assert "nom" not in payload["content"]
        assert "name" not in payload["content"]
        assert "Benali Mohamed" not in payload["content"].values()

    def test_multiline_values_concatenated(self):
        result = _make_result([
            ContentItem(type="label", text="Antecedents :", page=0, confidence=1.0, source="native"),
            ContentItem(type="value", text="Line 1", page=0, confidence=1.0, source="native"),
            ContentItem(type="value", text="Line 2", page=0, confidence=1.0, source="native"),
        ])
        payload = map_to_ms2_format(result, "R4", "fr", "en")
        assert payload["content"]["history"] == "Line 1\nLine 2"

    def test_metadata_contains_all_blocks(self):
        result = _make_result([
            ContentItem(type="label", text="Date :", page=0, confidence=1.0, source="native"),
            ContentItem(type="value", text="01/01/2026", page=0, confidence=1.0, source="native"),
            ContentItem(type="table", text="A\tB", page=0, confidence=1.0, source="native"),
        ])
        payload = map_to_ms2_format(result, "R5", "fr", "en")
        meta = payload["_metadata"]
        assert meta["pages_count"] == 1
        assert len(meta["blocks"]) == 3
        assert meta["blocks"][2]["type"] == "table"

    def test_table_not_in_translatable_content(self):
        result = _make_result([
            ContentItem(type="table", text="Col1\tCol2", page=0, confidence=1.0, source="native"),
        ])
        payload = map_to_ms2_format(result, "R6", "fr", "en")
        assert len(payload["content"]) == 0
        assert len(payload["_metadata"]["blocks"]) == 1


# ---------------------------------------------------------------------------
# Integration tests - real PDFs through full pipeline
# ---------------------------------------------------------------------------

class TestFullPipelineMs2:
    """
    Runs extract_native() -> map_to_ms2_format() on each real PDF.
    Validates the MS2 envelope and writes the JSON payload to disk.
    """

    @pytest.mark.parametrize("pdf_key", list(_PDFS.keys()))
    def test_full_pipeline_produces_valid_ms2_payload(self, pdf_key: str):
        pdf_path, output_path = _PDFS[pdf_key]
        pdf_bytes = _load_pdf(pdf_path)

        # Step 1: Extract native
        result = extract_native(
            pdf_bytes, pdf_path.name, request_id=f"ms2-test-{pdf_key}"
        )
        assert len(result.content) > 0

        # Step 2: Map to MS2
        payload = map_to_ms2_format(
            extraction_result=result,
            request_id=f"ms2-test-{pdf_key}",
            source_language="ar",
            target_language="fr",
        )

        # Envelope structure
        assert payload["request_id"] == f"ms2-test-{pdf_key}"
        assert payload["data_type"] == "structured"
        assert payload["source_language"] == "ar"
        assert payload["target_language"] == "fr"
        assert isinstance(payload["content"], dict)
        assert "_metadata" in payload

        # Metadata completeness
        meta = payload["_metadata"]
        assert meta["pages_count"] == result.pages_count
        assert meta["extraction_method"] == "native"
        assert len(meta["blocks"]) == len(result.content)

        # All content keys must be valid MS2 translatable keys
        for key in payload["content"]:
            assert key in DEFAULT_TRANSLATABLE_KEYS, (
                f"[{pdf_key}] Key {key!r} is not a valid MS2 translatable key"
            )

        # No private data leaked into content values
        for val in payload["content"].values():
            assert "Benali Mohamed" not in val
            assert "Jean Dupont" not in val

        # Write JSON payload
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        assert output_path.exists() and output_path.stat().st_size > 0

        print(f"\n[{pdf_key}]")
        print(f"  Blocks extracted : {len(result.content)}")
        print(f"  MS2 content keys : {list(payload['content'].keys())}")
        print(f"  Payload written  : {output_path.name}")
