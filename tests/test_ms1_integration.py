"""
Tests d'intégration MS1 seul (Phase 3 — Dev A).
Fichier : tests/test_ms1_integration.py

Objectif :
Tester le pipeline complet de MS1 de bout en bout (upload HTTP multipart -> 
détection de type -> extraction native/OCR -> structuration -> mapping MS2)
sans appeler MS2, en couvrant la liste exacte de la section 16 du cahier des charges.

Règles de conformité :
- Pas de contenu médical sensible dans les assertions (vérifications structurelles uniquement).
- Respect du format d'échange MS1 -> MS2 (request_id, data_type, content, _metadata).
- Standardisation des erreurs (success: false, request_id, error.code, error.message).
"""

from __future__ import annotations

import io
import struct
import zlib
from unittest.mock import patch

import pytest
import pymupdf
from fastapi.testclient import TestClient

from app.models.schemas import ContentItem, ExtractionResult
from main import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers pour fabriquer des documents médicaux synthétiques en mémoire
# ---------------------------------------------------------------------------


def _make_native_medical_pdf(
    sections: list[tuple[str, str]] | None = None,
) -> bytes:
    """
    Crée un document PDF natif avec texte médical structuré (label: valeur).
    PyMuPDF insère une couche de texte réelle avec des coordonnées vectorielles.
    """
    if sections is None:
        sections = [
            ("Patient", "Mohamed Ben Ali"),
            ("Date de naissance", "12/05/1985"),
            ("Diagnostic", "Hypertension arterielle"),
            ("Traitement", "Amlodipine 5 mg"),
            ("Posologie", "Un comprime par jour"),
        ]

    doc = pymupdf.open()
    page = doc.new_page()
    y = 50
    for label, val in sections:
        page.insert_text((50, y), f"{label} : {val}", fontsize=11)
        y += 30

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _make_multipage_pdf() -> bytes:
    """
    Crée un document PDF natif multi-paragraphes et multi-pages.
    """
    doc = pymupdf.open()
    # Page 1
    page1 = doc.new_page()
    page1.insert_text((50, 50), "Observation : Premier examen clinique detaille.", fontsize=11)
    page1.insert_text((50, 100), "Diagnostic : Syndrome grippal aigu.", fontsize=11)

    # Page 2
    page2 = doc.new_page()
    page2.insert_text((50, 50), "Traitement : Repos et hydratation constante.", fontsize=11)
    page2.insert_text((50, 100), "Notes : Surveillance temperature pendant 48 heures.", fontsize=11)

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _make_pdf_with_table() -> bytes:
    """
    Crée un PDF natif avec un tableau de données médicales (analyses de laboratoire),
    détectable par pdfplumber via les bordures vectorielles.
    """
    doc = pymupdf.open()
    page = doc.new_page()
    
    # En-tête label/valeur avant le tableau
    page.insert_text((50, 30), "Diagnostic : Bilan lipidique de routine", fontsize=11)

    # Dessin des lignes du tableau
    shape = page.new_shape()
    x0, y0 = 50, 60
    col_w, row_h = 100, 25
    cols, rows = 3, 3

    for r in range(rows + 1):
        y = y0 + r * row_h
        shape.draw_line((x0, y), (x0 + cols * col_w, y))
    for c in range(cols + 1):
        x = x0 + c * col_w
        shape.draw_line((x, y0), (x, y0 + rows * row_h))
    shape.finish(color=(0, 0, 0), width=1)
    shape.commit()

    # Insertion des cellules (Analyse, Resultat, Unite / Posologie)
    data = [
        ["Analyse", "Resultat", "Dosage"],
        ["Cholesterol", "2.40", "g/L"],
        ["Triglycerides", "1.50", "g/L"],
    ]
    for r, row_data in enumerate(data):
        for c, cell_text in enumerate(row_data):
            x = x0 + c * col_w + 5
            y = y0 + r * row_h + 17
            page.insert_text((x, y), cell_text, fontsize=9)

    # Traitement médical après tableau
    page.insert_text((50, 160), "Traitement : Atorvastatine 10 mg", fontsize=11)

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _make_scanned_pdf_bytes() -> bytes:
    """
    Crée un PDF sans couche de texte (détecté comme SCANNED_PDF).
    """
    doc = pymupdf.open()
    page = doc.new_page()
    # Dessine un rectangle graphique pour simuler un scan sans texte vectoriel
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(50, 50, 300, 200))
    shape.finish(color=(0.8, 0.8, 0.8), fill=(0.95, 0.95, 0.95))
    shape.commit()
    
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _make_fake_png_bytes() -> bytes:
    """Image PNG valide minimale (1x1 pixel)."""
    def chunk(name: bytes, data: bytes) -> bytes:
        c = name + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    raw = b"\x00\xff\xff\xff"
    idat = chunk(b"IDAT", zlib.compress(raw))
    iend = chunk(b"IEND", b"")
    return sig + ihdr + idat + iend


# ===========================================================================
# 1. Test PDF avec texte natif
# ===========================================================================


def test_native_pdf_extraction_pipeline():
    """
    Exigence section 16 : PDF contenant du texte.
    Vérifie :
    - HTTP 200 et structure enveloppe MS2
    - source="native" et confiance 1.0 (ou >= 0.99) sur tous les blocs
    - Clés traduisibles présentes dans content
    - Données non traduisibles (patient, date, posologie) exclues de content
    """
    pdf_bytes = _make_native_medical_pdf()

    response = client.post(
        "/extract/document",
        files={"file": ("certificat.pdf", pdf_bytes, "application/pdf")},
        data={"request_id": "REQ-NAT-001"},
    )

    assert response.status_code == 200
    body = response.json()

    # Enveloppe globale
    assert body["request_id"] == "REQ-NAT-001"
    assert body["data_type"] == "structured"
    assert body["source_language"] == "fr"
    assert body["target_language"] == "en"

    # Vérification des métadonnées
    assert "_metadata" in body
    metadata = body["_metadata"]
    assert metadata["extraction_method"] == "native"
    assert metadata["pages_count"] == 1
    assert len(metadata["blocks"]) > 0

    # Tous les blocs natifs doivent avoir source='native' et haute confiance
    for block in metadata["blocks"]:
        assert block["source"] == "native"
        assert block["confidence"] >= 0.99

    # Vérification de structure sans hardcoder de valeur médicale sensible
    content = body["content"]
    assert "diagnosis" in content
    assert isinstance(content["diagnosis"], str)
    assert len(content["diagnosis"]) > 0

    assert "treatment" in content
    assert isinstance(content["treatment"], str)
    assert len(content["treatment"]) > 0

    # Données non traduisibles strictement filtrées de content
    assert "patient" not in content
    assert "name" not in content
    assert "date" not in content
    assert "posologie" not in content


# ===========================================================================
# 2. Test PDF scanné
# ===========================================================================


def test_scanned_pdf_extraction_pipeline():
    """
    Exigence section 16 : PDF scanné.
    Vérifie :
    - Routage vers OCR
    - source commence par 'ocr'
    - Confiance présente et tracée dans _metadata
    """
    pdf_bytes = _make_scanned_pdf_bytes()

    # On simule le résultat OCR au niveau de l'orchestrateur pour garantir
    # la reproductibilité du test sans dépendre de Tesseract/GPU local
    mock_ocr_items = [
        ContentItem(
            type="label",
            text="Diagnostic :",
            page=0,
            bbox=(50.0, 50.0, 150.0, 70.0),
            confidence=0.88,
            source="ocr",
        ),
        ContentItem(
            type="value",
            text="Examen normal",
            page=0,
            bbox=(160.0, 50.0, 300.0, 70.0),
            confidence=0.85,
            source="ocr",
        ),
    ]
    mock_result = ExtractionResult(
        pages_count=1,
        extraction_method="ocr",
        content=mock_ocr_items,
    )

    with patch("app.parsing.orchestrator.extract_ocr", return_value=mock_result):
        response = client.post(
            "/extract/document",
            files={"file": ("scan_prescription.pdf", pdf_bytes, "application/pdf")},
            data={"request_id": "REQ-SCAN-002"},
        )

    assert response.status_code == 200
    body = response.json()

    assert body["request_id"] == "REQ-SCAN-002"
    metadata = body["_metadata"]
    assert metadata["extraction_method"] == "ocr"
    assert len(metadata["blocks"]) == 2

    # Vérifie source='ocr' et niveau de confiance signalé
    for block in metadata["blocks"]:
        assert block["source"].startswith("ocr")
        assert 0.0 <= block["confidence"] <= 1.0

    assert "diagnosis" in body["content"]
    assert isinstance(body["content"]["diagnosis"], str)


# ===========================================================================
# 3. Test Image
# ===========================================================================


def test_image_extraction_pipeline():
    """
    Exigence section 16 : Image (JPEG/PNG).
    Vérifie :
    - Même comportement que PDF scanné : extraction OCR
    - source='ocr' ou 'ocr_easyocr'
    - Format de réponse standard
    """
    img_bytes = _make_fake_png_bytes()

    mock_ocr_items = [
        ContentItem(
            type="label",
            text="Observations :",
            page=0,
            bbox=(10.0, 10.0, 80.0, 30.0),
            confidence=0.82,
            source="ocr_easyocr",
        ),
        ContentItem(
            type="value",
            text="Evolution favorable",
            page=0,
            bbox=(90.0, 10.0, 200.0, 30.0),
            confidence=0.80,
            source="ocr_easyocr",
        ),
    ]
    mock_result = ExtractionResult(
        pages_count=1,
        extraction_method="ocr",
        content=mock_ocr_items,
    )

    with patch("app.parsing.orchestrator.extract_ocr", return_value=mock_result):
        response = client.post(
            "/extract/document",
            files={"file": ("ordonnance.png", img_bytes, "image/png")},
            data={"request_id": "REQ-IMG-003"},
        )

    assert response.status_code == 200
    body = response.json()

    assert body["request_id"] == "REQ-IMG-003"
    metadata = body["_metadata"]
    assert metadata["extraction_method"] == "ocr"

    for block in metadata["blocks"]:
        assert "ocr" in block["source"]
        assert 0.0 <= block["confidence"] <= 1.0

    assert "observations" in body["content"]
    assert isinstance(body["content"]["observations"], str)


# ===========================================================================
# 4. Test Document multi-paragraphes
# ===========================================================================


def test_multipage_multiparan_order_preserved():
    """
    Exigence section 16 : Document avec plusieurs paragraphes.
    Vérifie :
    - Préservation stricte de l'ordre séquentiel des éléments dans _metadata['blocks']
    - Traçabilité des pages (page 0 puis page 1)
    - Concaténation et structuration MS2
    """
    pdf_bytes = _make_multipage_pdf()

    response = client.post(
        "/extract/document",
        files={"file": ("rapport_multipage.pdf", pdf_bytes, "application/pdf")},
        data={"request_id": "REQ-MULTI-004"},
    )

    assert response.status_code == 200
    body = response.json()
    metadata = body["_metadata"]

    assert metadata["pages_count"] == 2
    blocks = metadata["blocks"]
    assert len(blocks) >= 4

    # Vérification de l'ordre des pages dans les blocs
    page_indices = [b["page"] for b in blocks]
    assert page_indices == sorted(page_indices)
    assert 0 in page_indices
    assert 1 in page_indices

    # Vérifie que les champs des deux pages sont bien mappés
    content = body["content"]
    assert "observations" in content
    assert "diagnosis" in content
    assert "treatment" in content
    assert "notes" in content


# ===========================================================================
# 5. Test Document avec tableau
# ===========================================================================


def test_document_with_table_extraction():
    """
    Exigence section 16 : Document contenant un tableau.
    Vérifie :
    - Le tableau est extrait et présent dans _metadata['blocks'] avec type='table'
    - Les cellules non-traduisibles / métriques (dosages) sont exclues de content
    - Les champs textuels traduisibles (diagnostic, traitement) restent présents
    """
    pdf_bytes = _make_pdf_with_table()

    response = client.post(
        "/extract/document",
        files={"file": ("bilan_sanguin.pdf", pdf_bytes, "application/pdf")},
        data={"request_id": "REQ-TAB-005"},
    )

    assert response.status_code == 200
    body = response.json()
    metadata = body["_metadata"]

    # Le bloc tableau doit figurer dans les métadonnées pour MS3
    table_blocks = [b for b in metadata["blocks"] if b["type"] == "table"]
    assert len(table_blocks) > 0

    content = body["content"]
    assert "diagnosis" in content
    assert "treatment" in content

    # Les données de mesures et dosages ne doivent pas polluer 'content'
    assert "dosage" not in content
    assert "resultat" not in content
    assert "analyse" not in content


# ===========================================================================
# 6. Test Document illisible
# ===========================================================================


def test_unreadable_document_returns_standard_error():
    """
    Exigence section 16 : Document illisible.
    Vérifie :
    - Retourne l'erreur standardisée avec code DOCUMENT_UNREADABLE
    - Structure d'erreur conforme au cahier des charges (success:false, request_id, error.code)
    """
    # Cas 1 : fichier vide (0 octet)
    empty_bytes = b""
    response = client.post(
        "/extract/document",
        files={"file": ("empty.pdf", empty_bytes, "application/pdf")},
        data={"request_id": "REQ-ERR-006A"},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["request_id"] == "REQ-ERR-006A"
    assert body["error"]["code"] == "DOCUMENT_UNREADABLE"
    assert "message" in body["error"]

    # Cas 2 : fichier corrompu
    corrupt_bytes = b"%PDF-1.4 header but corrupt \x00\xff invalid trailer"
    response_corrupt = client.post(
        "/extract/document",
        files={"file": ("corrupt.pdf", corrupt_bytes, "application/pdf")},
        data={"request_id": "REQ-ERR-006B"},
    )

    assert response_corrupt.status_code == 400
    body_corrupt = response_corrupt.json()
    assert body_corrupt["success"] is False
    assert body_corrupt["request_id"] == "REQ-ERR-006B"
    assert body_corrupt["error"]["code"] == "DOCUMENT_UNREADABLE"


# ===========================================================================
# 7. Test Format non supporté (.docx)
# ===========================================================================


def test_unsupported_format_returns_standard_error():
    """
    Exigence section 16 : Format non supporté.
    Vérifie :
    - Rejet immédiat avec code UNSUPPORTED_FORMAT
    - HTTP 400
    """
    docx_bytes = b"fake docx content binary"
    response = client.post(
        "/extract/document",
        files={"file": ("compte_rendu.docx", docx_bytes, "application/vnd.openxmlformats-officedocument")},
        data={"request_id": "REQ-ERR-007"},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["request_id"] == "REQ-ERR-007"
    assert body["error"]["code"] == "UNSUPPORTED_FORMAT"
    assert "message" in body["error"]


# ===========================================================================
# 8. Test Label inconnu
# ===========================================================================


def test_unknown_label_is_ignored_safely():
    """
    Vérifie qu'un document comportant des labels exotiques ou inconnus
    ne provoque pas d'exception et que le dictionnaire content reste valide
    avec les seuls champs reconnus (extraction partielle robuste).
    """
    sections = [
        ("Numero de chambre", "304 B"),        # Inconnu
        ("Diagnostic", "Migraine ophtalmique"), # Connu
        ("Code interne service", "SRV-99"),     # Inconnu
        ("Traitement", "Paracetamol 1 g"),      # Connu
        ("Signature tampon", "Dr Valid"),       # Inconnu
    ]
    pdf_bytes = _make_native_medical_pdf(sections)

    response = client.post(
        "/extract/document",
        files={"file": ("partiel.pdf", pdf_bytes, "application/pdf")},
        data={"request_id": "REQ-UNK-008"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "REQ-UNK-008"

    content = body["content"]
    # Seuls les champs médicaux reconnus et traduisibles doivent être présents
    assert "diagnosis" in content
    assert "treatment" in content

    # Les labels inconnus ne doivent pas figurer comme clés
    assert "numero de chambre" not in content
    assert "code interne service" not in content
    assert "signature tampon" not in content
