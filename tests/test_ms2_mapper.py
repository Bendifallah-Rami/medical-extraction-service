"""
Tests unitaires pour le mapper MS2 (Phase 2 - Dev B)
Fichier : tests/test_ms2_mapper.py
"""

from app.models.schemas import ContentItem, ExtractionResult
from app.parsing.ms2_mapper import map_to_ms2_format


def _build_mock_result(items: list[ContentItem]) -> ExtractionResult:
    """Helper pour générer un ExtractionResult facilement dans nos tests."""
    return ExtractionResult(
        pages_count=1,
        extraction_method="ocr",
        content=items,
    )


def test_ms2_mapper_valid_labels():
    """
    Test 1 : Cas nominal.
    Vérifie que les labels médicaux valides sont bien reconnus et
    que leur texte est assigné à la bonne clé MS2 anglaise.
    """
    items = [
        ContentItem(type="label", text="Diagnostic :", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="value", text="Hypertension", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="label", text="Traitement", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="value", text="Amlodipine", page=0, confidence=1.0, source="ocr"),
    ]
    result = _build_mock_result(items)
    
    ms2_payload = map_to_ms2_format(result, "REQ-001", "fr", "en")
    content = ms2_payload["content"]
    
    assert "diagnosis" in content
    assert content["diagnosis"] == "Hypertension"
    assert "treatment" in content
    assert content["treatment"] == "Amlodipine"
    assert ms2_payload["request_id"] == "REQ-001"


def test_ms2_mapper_excluded_labels():
    """
    Test 2 : Exclusions (Vie privée et non-traduisibles).
    Vérifie que les champs comme le nom du patient ou les dates
    sont filtrés et n'apparaissent pas dans le dictionnaire à traduire.
    """
    items = [
        ContentItem(type="label", text="Nom du patient :", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="value", text="Jean Dupont", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="label", text="Date :", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="value", text="12/04/2026", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="label", text="Allergies :", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="value", text="Pénicilline", page=0, confidence=1.0, source="ocr"),
    ]
    result = _build_mock_result(items)
    
    ms2_payload = map_to_ms2_format(result, "REQ-002", "fr", "en")
    content = ms2_payload["content"]
    
    # "Allergies" doit passer
    assert "allergies" in content
    assert content["allergies"] == "Pénicilline"
    
    # "Nom" et "Date" ne doivent absolument pas être envoyés à MS2
    assert "patient" not in content
    assert "name" not in content
    assert "date" not in content
    # Leurs valeurs ne doivent pas non plus se retrouver orphelines
    assert "Jean Dupont" not in content.values()


def test_ms2_mapper_multiline_values():
    """
    Test 3 : Valeurs multi-lignes.
    Vérifie que plusieurs blocs 'value' consécutifs sous un même 'label'
    sont bien fusionnés avec un saut de ligne.
    """
    items = [
        ContentItem(type="label", text="Antécédents :", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="value", text="Ligne 1", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="value", text="Ligne 2", page=0, confidence=1.0, source="ocr"),
    ]
    result = _build_mock_result(items)
    
    ms2_payload = map_to_ms2_format(result, "REQ-003", "fr", "en")
    content = ms2_payload["content"]
    
    assert "history" in content
    # On s'attend à ce que les deux lignes soient concaténées avec \n
    assert content["history"] == "Ligne 1\nLigne 2"


def test_ms2_mapper_metadata_retention():
    """
    Test 4 : Conservation pour MS3.
    Vérifie que le payload contient bien la clé `_metadata` et que TOUS
    les blocs originaux (même exclus ou tableaux) y sont présents pour MS3.
    """
    items = [
        ContentItem(type="label", text="Date :", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="value", text="12/04/2026", page=0, confidence=1.0, source="ocr"),
        ContentItem(type="table", text="Col1\tCol2", page=0, confidence=1.0, source="ocr"),
    ]
    result = _build_mock_result(items)
    
    ms2_payload = map_to_ms2_format(result, "REQ-004", "fr", "en")
    
    assert "_metadata" in ms2_payload
    metadata = ms2_payload["_metadata"]
    
    # Le dictionnaire `content` (traduction) doit être vide
    assert len(ms2_payload["content"]) == 0
    
    # MAIS la liste des blocs pour MS3 doit contenir les 3 éléments originaux
    assert "blocks" in metadata
    assert len(metadata["blocks"]) == 3
    assert metadata["blocks"][0]["text"] == "Date :"
    assert metadata["blocks"][2]["type"] == "table"


def test_ms2_mapper_unlabelled_handwritten_prescription():
    """
    Test 5 : Ordonnance manuscrite sans labels formels.
    Les lignes de médicaments et posologies doivent être acheminées vers 'prescription'.
    """
    items = [
        ContentItem(type="value", text="Augmentin 1g 1 sachet matin et soir pendant 7 jours", page=0, confidence=0.91, source="ocr_trocr"),
        ContentItem(type="value", text="Doliprane 1000mg 1 cp si douleur ou fievre", page=0, confidence=0.88, source="ocr_trocr"),
    ]
    result = ExtractionResult(pages_count=1, extraction_method="ocr_trocr", content=items)

    ms2_payload = map_to_ms2_format(result, "REQ-005", "fr", "en")
    content = ms2_payload["content"]

    assert "prescription" in content
    assert "Augmentin 1g" in content["prescription"]
    assert "Doliprane 1000mg" in content["prescription"]


def test_ms2_mapper_unlabelled_handwritten_doctor_notes():
    """
    Test 6 : Notes médicales manuscrites sans labels.
    Les observations cliniques doivent être acheminées vers 'notes'.
    """
    items = [
        ContentItem(type="value", text="Patient febrile avec toux grasse depuis 3 jours", page=0, confidence=0.87, source="ocr_trocr"),
        ContentItem(type="value", text="Rales bronchiques bilateraux a l'auscultation", page=0, confidence=0.85, source="ocr_trocr"),
    ]
    result = ExtractionResult(pages_count=1, extraction_method="ocr_trocr", content=items)

    ms2_payload = map_to_ms2_format(result, "REQ-006", "fr", "en")
    content = ms2_payload["content"]

    assert "notes" in content
    assert "Patient febrile" in content["notes"]
    assert "Rales bronchiques" in content["notes"]


def test_ms2_mapper_arabic_handwritten_prescription():
    """
    Test 7 : Ordonnance manuscrite en arabe.
    Doit être acheminée vers 'prescription'.
    """
    items = [
        ContentItem(type="value", text="أموكسيسيلين 500 مغ كبسولة 3 مرات يوميا", page=0, confidence=0.90, source="ocr_trocr"),
        ContentItem(type="value", text="باراسيتامول 1 غرام عند الحاجة", page=0, confidence=0.89, source="ocr_trocr"),
    ]
    result = ExtractionResult(pages_count=1, extraction_method="ocr_trocr", content=items)

    ms2_payload = map_to_ms2_format(result, "REQ-007", "ar", "fr")
    content = ms2_payload["content"]

    assert "prescription" in content
    assert "أموكسيسيلين" in content["prescription"]
    assert "باراسيتامول" in content["prescription"]

